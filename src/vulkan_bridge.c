// Vulkan 1.2 compute bridge: implements the bc_* contract of metal_bridge.h on Linux.
// libvulkan.so.1 is opened at run time via dlopen, so builds need no Vulkan SDK installed.
// Uses VK_KHR_buffer_device_address (zero descriptor sets), 104-byte push constants,
// specialization constants, and VK_EXT_external_memory_host zero-copy mmap on AMD APUs.

#define _GNU_SOURCE
#define VK_NO_PROTOTYPES
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

#include "kernels/vulkan/vk_headers/vulkan/vulkan_core.h"
#include "metal_bridge.h"

#if __has_include("kernels/vulkan/kernels_spv.h")
#include "kernels/vulkan/kernels_spv.h"
#define BC_VK_HAVE_KERNELS 1
#else
#define BC_VK_HAVE_KERNELS 0
#endif

static _Thread_local char bc_err[2048];
static int32_t bc_fail(const char *msg) {
    snprintf(bc_err, sizeof bc_err, "%s", msg ? msg : "unknown Vulkan error");
    return -1;
}
static int32_t bc_fail_vk(VkResult r, const char *what) {
    snprintf(bc_err, sizeof bc_err, "%s: VkResult %d", what, (int)r);
    return -1;
}
#define VK_TRY(call, what) do { VkResult r_ = (call); if (r_ != VK_SUCCESS) return bc_fail_vk(r_, what); } while (0)

uint64_t bc_last_error(uint8_t *buf, size_t len) {
    size_t n = strlen(bc_err);
    memcpy(buf, bc_err, n < len ? n : len);
    return n < len ? n : len;
}

static uint64_t bc_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

// Dynamic Vulkan loader state.
static pthread_once_t bc_vk_once = PTHREAD_ONCE_INIT;
static char bc_vk_load_err[256];
static PFN_vkGetInstanceProcAddr pfn_vkGetInstanceProcAddr = NULL;
static PFN_vkCreateInstance pfn_vkCreateInstance = NULL;
static PFN_vkEnumerateInstanceVersion pfn_vkEnumerateInstanceVersion = NULL;

static void bc_vk_load_loader(void) {
    void *so = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!so) so = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!so) {
        snprintf(bc_vk_load_err, sizeof bc_vk_load_err, "no Vulkan loader found (cannot load libvulkan.so.1)");
        return;
    }
    *(void **)&pfn_vkGetInstanceProcAddr = dlsym(so, "vkGetInstanceProcAddr");
    if (!pfn_vkGetInstanceProcAddr) {
        snprintf(bc_vk_load_err, sizeof bc_vk_load_err, "libvulkan.so.1 missing vkGetInstanceProcAddr");
        return;
    }
    pfn_vkCreateInstance = (PFN_vkCreateInstance)pfn_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    pfn_vkEnumerateInstanceVersion = (PFN_vkEnumerateInstanceVersion)pfn_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion");
    if (!pfn_vkCreateInstance) {
        snprintf(bc_vk_load_err, sizeof bc_vk_load_err, "libvulkan.so.1 missing vkCreateInstance");
    }
}

enum { BC_DEV = 0xB1E0, BC_QUEUE, BC_BUF, BC_LIB, BC_PIPE, BC_CB, BC_ENC, BC_FILE };
enum { BC_SLOTS = 8, BC_U32S = 10 };

typedef struct {
    uint64_t ptr[BC_SLOTS];
    uint32_t u[BC_U32S];
} bc_vk_pc;
static_assert(sizeof(bc_vk_pc) == 104, "push constant layout must be 104 bytes");

typedef struct {
    uint32_t kind;
    atomic_uint refs;
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice dev;
    uint32_t queue_family;
    VkQueue queue;
    pthread_mutex_t queue_lock;
    VkCommandPool cmd_pool;
    VkPipelineLayout pipe_layout;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint64_t total_mem;
    _Atomic uint64_t allocated;
    uint32_t max_wg_invocations;
    uint32_t subgroup_size;
    float timestamp_period;
    uint32_t timestamp_valid_bits;
    bool has_ext_mem_host;
    bool prefer_gtt;
    uint64_t host_align;
    VkBuffer exp_stg_buf;
    VkDeviceMemory exp_stg_mem;
    uint8_t *exp_stg_ptr;
    size_t exp_stg_len;

    // Instance & device dispatch table.
    PFN_vkDestroyInstance DestroyInstance;
    PFN_vkDestroyDevice DestroyDevice;
    PFN_vkGetDeviceQueue GetDeviceQueue;
    PFN_vkCreateBuffer CreateBuffer;
    PFN_vkDestroyBuffer DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
    PFN_vkAllocateMemory AllocateMemory;
    PFN_vkFreeMemory FreeMemory;
    PFN_vkBindBufferMemory BindBufferMemory;
    PFN_vkMapMemory MapMemory;
    PFN_vkUnmapMemory UnmapMemory;
    PFN_vkGetBufferDeviceAddress GetBufferDeviceAddress;
    PFN_vkGetMemoryHostPointerPropertiesEXT GetMemoryHostPointerPropertiesEXT;
    PFN_vkCreateShaderModule CreateShaderModule;
    PFN_vkDestroyShaderModule DestroyShaderModule;
    PFN_vkCreatePipelineLayout CreatePipelineLayout;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout;
    PFN_vkCreateComputePipelines CreateComputePipelines;
    PFN_vkDestroyPipeline DestroyPipeline;
    PFN_vkCreateCommandPool CreateCommandPool;
    PFN_vkDestroyCommandPool DestroyCommandPool;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers;
    PFN_vkFreeCommandBuffers FreeCommandBuffers;
    PFN_vkBeginCommandBuffer BeginCommandBuffer;
    PFN_vkEndCommandBuffer EndCommandBuffer;
    PFN_vkResetCommandBuffer ResetCommandBuffer;
    PFN_vkCmdBindPipeline CmdBindPipeline;
    PFN_vkCmdPushConstants CmdPushConstants;
    PFN_vkCmdDispatch CmdDispatch;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier;
    PFN_vkCmdFillBuffer CmdFillBuffer;
    PFN_vkCmdCopyBuffer CmdCopyBuffer;
    PFN_vkCreateFence CreateFence;
    PFN_vkDestroyFence DestroyFence;
    PFN_vkWaitForFences WaitForFences;
    PFN_vkResetFences ResetFences;
    PFN_vkQueueSubmit QueueSubmit;
    PFN_vkQueueWaitIdle QueueWaitIdle;
    PFN_vkCreateQueryPool CreateQueryPool;
    PFN_vkDestroyQueryPool DestroyQueryPool;
    PFN_vkCmdResetQueryPool CmdResetQueryPool;
    PFN_vkCmdWriteTimestamp CmdWriteTimestamp;
    PFN_vkGetQueryPoolResults GetQueryPoolResults;
} bc_dev;

typedef struct {
    uint32_t kind;
    bc_dev *dev;
    uint64_t epoch_ns;
    VkCommandBuffer cached_cmd;
    VkFence cached_fence;
    bool cache_busy;
    uint64_t cb_seq;
} bc_queue;

typedef struct {
    uint32_t kind;
    bc_dev *dev;
    VkBuffer buf;
    VkDeviceMemory mem;
    uint64_t bda;
    uint64_t len;
    uint8_t *mapped;     // persistent host pointer if HOST_VISIBLE
    uint8_t *file_map;   // mmap() or posix_memalign() pointer if zero-copy imported
    size_t file_map_len;
    bool is_imported_host;
    bool is_malloc_host;
    bool is_readonly;
    uint32_t mem_type;
} bc_buf;

typedef struct {
    uint32_t kind;
    atomic_uint refs;
    bc_dev *dev;
} bc_lib;

typedef struct {
    uint32_t kind;
    bc_lib *lib;
    VkPipeline pipe;
    uint32_t consts[5];
    uint32_t req_tx, req_ty, req_tz;
    uint32_t words_mask;
    uint32_t primary_u_slot;
    uint32_t secondary_u_slot;
    char name[48];
} bc_pipe;

#define BC_PROF_MAX 768
typedef struct {
    const char *name;
    uint32_t gx;
} bc_prof_entry;

typedef struct {
    uint32_t kind;
    bc_queue *queue;
    VkCommandBuffer cmd;
    VkFence fence;
    VkQueryPool qpool;
    uint64_t submit_ns;
    bool submitted;
    bool has_timestamps;
    bool from_pool;
    bool prof_active;
    uint32_t prof_count;
    bc_prof_entry *prof_entries;
} bc_cb;

typedef struct {
    uint32_t kind;
    bc_cb *cb;
    bc_pipe *pipe;
    bc_vk_pc pc;
    uint32_t bound_bufs;
    uint32_t bound_words;
} bc_enc;

static void *bc_get(uint64_t h, uint32_t kind) {
    void *p = (void *)(uintptr_t)h;
    return p && *(uint32_t *)p == kind ? p : NULL;
}
static uint64_t bc_handle(void *p) { return (uint64_t)(uintptr_t)p; }
static bc_dev *bc_dev_ref(bc_dev *d) { atomic_fetch_add(&d->refs, 1); return d; }

typedef struct {
    uint32_t kind;
    uint8_t *map;
    size_t map_len;
    uint64_t file_len;
} bc_file;

static void bc_dev_unref(bc_dev *d) {
    if (atomic_fetch_sub(&d->refs, 1) != 1) return;
    if (d->dev) {
        if (d->QueueWaitIdle && d->queue) d->QueueWaitIdle(d->queue);
        if (d->exp_stg_mem) {
            if (d->exp_stg_ptr) d->UnmapMemory(d->dev, d->exp_stg_mem);
            d->FreeMemory(d->dev, d->exp_stg_mem, NULL);
        }
        if (d->exp_stg_buf) d->DestroyBuffer(d->dev, d->exp_stg_buf, NULL);
        if (d->pipe_layout) d->DestroyPipelineLayout(d->dev, d->pipe_layout, NULL);
        if (d->cmd_pool) d->DestroyCommandPool(d->dev, d->cmd_pool, NULL);
        d->DestroyDevice(d->dev, NULL);
    }
    if (d->instance && d->DestroyInstance) d->DestroyInstance(d->instance, NULL);
    pthread_mutex_destroy(&d->queue_lock);
    free(d);
}

static void bc_lib_unref(bc_lib *l) {
    if (atomic_fetch_sub(&l->refs, 1) != 1) return;
    bc_dev_unref(l->dev);
    free(l);
}

static uint64_t bc_read_amdgpu_sysfs(const char *leaf) {
    char path[128];
    for (int i = 0; i < 2; i++) {
        snprintf(path, sizeof path, "/sys/class/drm/card%d/device/%s", i, leaf);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        unsigned long long v = 0;
        int ok = (fscanf(f, "%llu", &v) == 1);
        fclose(f);
        if (ok && v > 0) return (uint64_t)v;
    }
    return 0;
}

static uint64_t bc_read_amdgpu_gtt_total(void) {
    uint64_t v = bc_read_amdgpu_sysfs("mem_info_gtt_total");
    return v > 0 ? v : UINT64_MAX;
}

static uint64_t bc_read_amdgpu_vram_total(void) {
    return bc_read_amdgpu_sysfs("mem_info_vram_total");
}

static int32_t bc_find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t type_bits,
                                VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref,
                                VkMemoryPropertyFlags avoid) {
    int32_t tier1 = -1; // req | pref, no avoid
    int32_t tier2 = -1; // req, no avoid
    int32_t tier3 = -1; // req | pref
    int32_t tier4 = -1; // req
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if (!(type_bits & (1u << i))) continue;
        VkMemoryPropertyFlags flags = mp->memoryTypes[i].propertyFlags;
        if ((flags & req) != req) continue;
        bool has_pref = (flags & pref) == pref;
        bool ok_avoid = (flags & avoid) == 0;
        if (has_pref && ok_avoid && tier1 < 0) tier1 = (int32_t)i;
        if (ok_avoid && tier2 < 0) tier2 = (int32_t)i;
        if (has_pref && tier3 < 0) tier3 = (int32_t)i;
        if (tier4 < 0) tier4 = (int32_t)i;
    }
    if (tier1 >= 0) return tier1;
    if (tier2 >= 0) return tier2;
    if (tier3 >= 0) return tier3;
    return tier4;
}

static int32_t bc_submit_oneshot(bc_dev *d, VkCommandBuffer cmd) {
    VK_TRY(d->EndCommandBuffer(cmd), "vkEndCommandBuffer");
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence = VK_NULL_HANDLE;
    VK_TRY(d->CreateFence(d->dev, &fci, NULL, &fence), "vkCreateFence");
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    pthread_mutex_lock(&d->queue_lock);
    VkResult r = d->QueueSubmit(d->queue, 1, &si, fence);
    pthread_mutex_unlock(&d->queue_lock);
    if (r == VK_SUCCESS) r = d->WaitForFences(d->dev, 1, &fence, VK_TRUE, UINT64_MAX);
    d->DestroyFence(d->dev, fence, NULL);
    if (r != VK_SUCCESS) return bc_fail_vk(r, "oneshot submit");
    return 0;
}

static int32_t bc_alloc_oneshot_cmd(bc_dev *d, VkCommandBuffer *out_cmd) {
    VkCommandBufferAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = d->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    pthread_mutex_lock(&d->queue_lock);
    VkResult r = d->AllocateCommandBuffers(d->dev, &ai, out_cmd);
    pthread_mutex_unlock(&d->queue_lock);
    if (r != VK_SUCCESS) return bc_fail_vk(r, "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    r = d->BeginCommandBuffer(*out_cmd, &bi);
    if (r != VK_SUCCESS) {
        pthread_mutex_lock(&d->queue_lock);
        d->FreeCommandBuffers(d->dev, d->cmd_pool, 1, out_cmd);
        pthread_mutex_unlock(&d->queue_lock);
        return bc_fail_vk(r, "vkBeginCommandBuffer");
    }
    return 0;
}

static void bc_free_cmd(bc_dev *d, VkCommandBuffer cmd) {
    pthread_mutex_lock(&d->queue_lock);
    d->FreeCommandBuffers(d->dev, d->cmd_pool, 1, &cmd);
    pthread_mutex_unlock(&d->queue_lock);
}

#define LOAD_DEV_FN(d, name) do { \
    (d)->name = (PFN_vk##name)pfn_getDevProc((d)->dev, "vk" #name); \
    if (!(d)->name) { bc_fail("Vulkan device missing vk" #name); bc_dev_unref(d); return -1; } \
} while (0)

int32_t bc_device_open(uint64_t *out_dev, uint64_t *out_queue) {
    pthread_once(&bc_vk_once, bc_vk_load_loader);
    if (bc_vk_load_err[0]) return bc_fail(bc_vk_load_err);

    uint32_t api_ver = VK_API_VERSION_1_2;
    if (pfn_vkEnumerateInstanceVersion) {
        uint32_t v = 0;
        if (pfn_vkEnumerateInstanceVersion(&v) == VK_SUCCESS && v >= VK_API_VERSION_1_2) {
            api_ver = v >= VK_API_VERSION_1_3 ? VK_API_VERSION_1_3 : VK_API_VERSION_1_2;
        }
    }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "llama.blood",
        .applicationVersion = 1,
        .pEngineName = "llama.blood-vulkan",
        .engineVersion = 1,
        .apiVersion = api_ver,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };

    bc_dev *d = calloc(1, sizeof *d);
    if (!d) return bc_fail("out of memory");
    d->kind = BC_DEV;
    atomic_store(&d->refs, 1);
    pthread_mutex_init(&d->queue_lock, NULL);

    VkResult r = pfn_vkCreateInstance(&ici, NULL, &d->instance);
    if (r != VK_SUCCESS) { bc_dev_unref(d); return bc_fail_vk(r, "vkCreateInstance"); }

    d->DestroyInstance = (PFN_vkDestroyInstance)pfn_vkGetInstanceProcAddr(d->instance, "vkDestroyInstance");
    PFN_vkEnumeratePhysicalDevices pfn_enumPhys = (PFN_vkEnumeratePhysicalDevices)pfn_vkGetInstanceProcAddr(d->instance, "vkEnumeratePhysicalDevices");
    PFN_vkGetPhysicalDeviceProperties2 pfn_getProps2 = (PFN_vkGetPhysicalDeviceProperties2)pfn_vkGetInstanceProcAddr(d->instance, "vkGetPhysicalDeviceProperties2");
    PFN_vkGetPhysicalDeviceFeatures2 pfn_getFeats2 = (PFN_vkGetPhysicalDeviceFeatures2)pfn_vkGetInstanceProcAddr(d->instance, "vkGetPhysicalDeviceFeatures2");
    PFN_vkGetPhysicalDeviceMemoryProperties pfn_getMemProps = (PFN_vkGetPhysicalDeviceMemoryProperties)pfn_vkGetInstanceProcAddr(d->instance, "vkGetPhysicalDeviceMemoryProperties");
    PFN_vkGetPhysicalDeviceQueueFamilyProperties pfn_getQProps = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)pfn_vkGetInstanceProcAddr(d->instance, "vkGetPhysicalDeviceQueueFamilyProperties");
    PFN_vkEnumerateDeviceExtensionProperties pfn_enumDevExt = (PFN_vkEnumerateDeviceExtensionProperties)pfn_vkGetInstanceProcAddr(d->instance, "vkEnumerateDeviceExtensionProperties");
    PFN_vkCreateDevice pfn_createDev = (PFN_vkCreateDevice)pfn_vkGetInstanceProcAddr(d->instance, "vkCreateDevice");
    PFN_vkGetDeviceProcAddr pfn_getDevProc = (PFN_vkGetDeviceProcAddr)pfn_vkGetInstanceProcAddr(d->instance, "vkGetDeviceProcAddr");

    if (!pfn_enumPhys || !pfn_getProps2 || !pfn_getFeats2 || !pfn_getMemProps || !pfn_getQProps || !pfn_enumDevExt || !pfn_createDev || !pfn_getDevProc) {
        bc_dev_unref(d);
        return bc_fail("Vulkan instance missing core 1.2 entrypoints");
    }

    uint32_t n_phys = 0;
    r = pfn_enumPhys(d->instance, &n_phys, NULL);
    if (r != VK_SUCCESS || n_phys == 0) {
        bc_dev_unref(d);
        return bc_fail("no Vulkan GPU found");
    }
    if (n_phys > 16) n_phys = 16;
    VkPhysicalDevice phys_list[16];
    pfn_enumPhys(d->instance, &n_phys, phys_list);

    const char *env_dev = getenv("LLAMA_BLOOD_VK_DEVICE");
    int best_idx = -1, best_score = -1;
    uint32_t best_qf = 0;
    for (uint32_t i = 0; i < n_phys; i++) {
        VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        pfn_getProps2(phys_list[i], &p2);
        if (p2.properties.apiVersion < VK_API_VERSION_1_2) continue;

        uint32_t qcount = 0;
        pfn_getQProps(phys_list[i], &qcount, NULL);
        if (qcount == 0) continue;
        if (qcount > 16) qcount = 16;
        VkQueueFamilyProperties qprops[16];
        pfn_getQProps(phys_list[i], &qcount, qprops);
        int qf = -1;
        for (uint32_t q = 0; q < qcount; q++) {
            if (qprops[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                qf = (int)q;
                if (!(qprops[q].queueFlags & VK_QUEUE_GRAPHICS_BIT)) break; // prefer dedicated compute queue
            }
        }
        if (qf < 0) continue;

        if (env_dev && *env_dev) {
            char *end = NULL;
            long idx = strtol(env_dev, &end, 10);
            if (end != env_dev && *end == '\0') {
                if ((long)i == idx) { best_idx = (int)i; best_qf = (uint32_t)qf; break; }
                continue;
            }
            if (strstr(p2.properties.deviceName, env_dev)) {
                best_idx = (int)i; best_qf = (uint32_t)qf; break;
            }
            continue;
        }

        int score = 1;
        if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 100;
        else if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 90;
        else if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 50;
        else if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 10;
        if (score > best_score) {
            best_score = score;
            best_idx = (int)i;
            best_qf = (uint32_t)qf;
        }
    }
    if (best_idx < 0) {
        bc_dev_unref(d);
        return bc_fail("no Vulkan 1.2+ compute device found");
    }

    d->phys = phys_list[best_idx];
    d->queue_family = best_qf;

    // Query device properties, subgroup size, and VK_EXT_external_memory_host support.
    uint32_t ext_count = 0;
    pfn_enumDevExt(d->phys, NULL, &ext_count, NULL);
    VkExtensionProperties *exts = ext_count ? calloc(ext_count, sizeof *exts) : NULL;
    if (exts) pfn_enumDevExt(d->phys, NULL, &ext_count, exts);
    bool has_ext_host = false;
    for (uint32_t i = 0; i < ext_count; i++) {
        if (strcmp(exts[i].extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
            has_ext_host = true;
            break;
        }
    }
    free(exts);

    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
    };
    VkPhysicalDeviceSubgroupProperties sg_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
        .pNext = has_ext_host ? (void *)&host_props : NULL,
    };
    VkPhysicalDeviceProperties2 p2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &sg_props,
    };
    pfn_getProps2(d->phys, &p2);
    d->max_wg_invocations = p2.properties.limits.maxComputeWorkGroupInvocations;
    d->subgroup_size = sg_props.subgroupSize ? sg_props.subgroupSize : 32;
    d->timestamp_period = p2.properties.limits.timestampPeriod;
    d->has_ext_mem_host = has_ext_host && host_props.minImportedHostPointerAlignment > 0;
    d->host_align = host_props.minImportedHostPointerAlignment;

    uint32_t qcount = 0;
    pfn_getQProps(d->phys, &qcount, NULL);
    VkQueueFamilyProperties qprops[16];
    if (qcount > 16) qcount = 16;
    pfn_getQProps(d->phys, &qcount, qprops);
    d->timestamp_valid_bits = best_qf < qcount ? qprops[best_qf].timestampValidBits : 0;

    pfn_getMemProps(d->phys, &d->mem_props);
    uint64_t dev_local_sum = 0, any_sum = 0;
    for (uint32_t i = 0; i < d->mem_props.memoryHeapCount; i++) {
        uint64_t sz = d->mem_props.memoryHeaps[i].size;
        if (d->mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) dev_local_sum += sz;
        if (sz > any_sum) any_sum = sz;
    }
    d->total_mem = dev_local_sum ? dev_local_sum : any_sum;

    // On small-VRAM unified APUs (e.g. AMD Vega 11 RADV RAVEN with 256 MiB VRAM carve-out
    // + 8 GiB GTT), DEVICE_LOCAL memory maps to AMDGPU_GEM_DOMAIN_VRAM | GTT and fills the
    // 256 MiB VRAM carve-out, starving GPU VM page tables (-ENOMEM BO_VA). Prefer pure
    // uncached Write-Combined GTT (HOST_VISIBLE | HOST_COHERENT without DEVICE_LOCAL or
    // HOST_CACHED) which keeps pod VRAM <= 16 MiB at full un-snooped GPU read bandwidth.
    bool has_pure_gtt_wc = false;
    for (uint32_t i = 0; i < d->mem_props.memoryTypeCount; i++) {
        VkMemoryPropertyFlags pf = d->mem_props.memoryTypes[i].propertyFlags;
        if ((pf & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
            !(pf & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT))) {
            has_pure_gtt_wc = true;
            break;
        }
    }
    uint64_t sysfs_vram = bc_read_amdgpu_vram_total();
    bool small_vram_apu = (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) &&
                          has_pure_gtt_wc &&
                          ((dev_local_sum > 0 && dev_local_sum <= 1024ull * 1024ull * 1024ull) ||
                           (sysfs_vram > 0 && sysfs_vram <= 1024ull * 1024ull * 1024ull));
    const char *env_gtt = getenv("LLAMA_BLOOD_VK_PREFER_GTT");
    if (env_gtt && strcmp(env_gtt, "1") == 0) d->prefer_gtt = has_pure_gtt_wc;
    else if (env_gtt && strcmp(env_gtt, "0") == 0) d->prefer_gtt = false;
    else d->prefer_gtt = small_vram_apu;

    // Query and enable required Vulkan 1.2 features.
    VkPhysicalDeviceVulkan12Features f12_avail = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    VkPhysicalDeviceFeatures2 f2_avail = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f12_avail };
    pfn_getFeats2(d->phys, &f2_avail);

    if (!f12_avail.bufferDeviceAddress || !f12_avail.shaderFloat16 || !f12_avail.shaderInt8 ||
        !f12_avail.storageBuffer8BitAccess || !f12_avail.scalarBlockLayout ||
        !f2_avail.features.shaderInt16 || !f2_avail.features.shaderInt64) {
        bc_dev_unref(d);
        return bc_fail("Vulkan device lacks required 1.2 compute features (BDA/fp16/int8/int16/int64/scalarBlockLayout)");
    }

    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .storageBuffer8BitAccess = VK_TRUE,
        .shaderFloat16 = VK_TRUE,
        .shaderInt8 = VK_TRUE,
        .scalarBlockLayout = VK_TRUE,
        .bufferDeviceAddress = VK_TRUE,
        .uniformAndStorageBuffer8BitAccess = f12_avail.uniformAndStorageBuffer8BitAccess,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &f12,
        .features = {
            .shaderInt16 = VK_TRUE,
            .shaderInt64 = VK_TRUE,
        },
    };
    // Enable 16-bit storage if exposed via Vulkan 1.1 features struct.
    VkPhysicalDeviceVulkan11Features f11_avail = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
    VkPhysicalDeviceFeatures2 f2_11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11_avail };
    pfn_getFeats2(d->phys, &f2_11);
    VkPhysicalDeviceVulkan11Features f11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &f12,
        .storageBuffer16BitAccess = f11_avail.storageBuffer16BitAccess,
    };
    f2.pNext = &f11;

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = d->queue_family,
        .queueCount = 1,
        .pQueuePriorities = &qprio,
    };
    const char *dev_exts[1] = { VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &f2,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = d->has_ext_mem_host ? 1u : 0u,
        .ppEnabledExtensionNames = d->has_ext_mem_host ? dev_exts : NULL,
    };

    r = pfn_createDev(d->phys, &dci, NULL, &d->dev);
    if (r != VK_SUCCESS) { bc_dev_unref(d); return bc_fail_vk(r, "vkCreateDevice"); }

    LOAD_DEV_FN(d, DestroyDevice);
    LOAD_DEV_FN(d, GetDeviceQueue);
    LOAD_DEV_FN(d, CreateBuffer);
    LOAD_DEV_FN(d, DestroyBuffer);
    LOAD_DEV_FN(d, GetBufferMemoryRequirements);
    LOAD_DEV_FN(d, AllocateMemory);
    LOAD_DEV_FN(d, FreeMemory);
    LOAD_DEV_FN(d, BindBufferMemory);
    LOAD_DEV_FN(d, MapMemory);
    LOAD_DEV_FN(d, UnmapMemory);
    LOAD_DEV_FN(d, GetBufferDeviceAddress);
    LOAD_DEV_FN(d, CreateShaderModule);
    LOAD_DEV_FN(d, DestroyShaderModule);
    LOAD_DEV_FN(d, CreatePipelineLayout);
    LOAD_DEV_FN(d, DestroyPipelineLayout);
    LOAD_DEV_FN(d, CreateComputePipelines);
    LOAD_DEV_FN(d, DestroyPipeline);
    LOAD_DEV_FN(d, CreateCommandPool);
    LOAD_DEV_FN(d, DestroyCommandPool);
    LOAD_DEV_FN(d, AllocateCommandBuffers);
    LOAD_DEV_FN(d, FreeCommandBuffers);
    LOAD_DEV_FN(d, BeginCommandBuffer);
    LOAD_DEV_FN(d, EndCommandBuffer);
    LOAD_DEV_FN(d, ResetCommandBuffer);
    LOAD_DEV_FN(d, CmdBindPipeline);
    LOAD_DEV_FN(d, CmdPushConstants);
    LOAD_DEV_FN(d, CmdDispatch);
    LOAD_DEV_FN(d, CmdPipelineBarrier);
    LOAD_DEV_FN(d, CmdFillBuffer);
    LOAD_DEV_FN(d, CmdCopyBuffer);
    LOAD_DEV_FN(d, CreateFence);
    LOAD_DEV_FN(d, DestroyFence);
    LOAD_DEV_FN(d, WaitForFences);
    LOAD_DEV_FN(d, ResetFences);
    LOAD_DEV_FN(d, QueueSubmit);
    LOAD_DEV_FN(d, QueueWaitIdle);
    LOAD_DEV_FN(d, CreateQueryPool);
    LOAD_DEV_FN(d, DestroyQueryPool);
    LOAD_DEV_FN(d, CmdResetQueryPool);
    LOAD_DEV_FN(d, CmdWriteTimestamp);
    LOAD_DEV_FN(d, GetQueryPoolResults);
    if (d->has_ext_mem_host) {
        d->GetMemoryHostPointerPropertiesEXT = (PFN_vkGetMemoryHostPointerPropertiesEXT)pfn_getDevProc(d->dev, "vkGetMemoryHostPointerPropertiesEXT");
        if (!d->GetMemoryHostPointerPropertiesEXT) d->has_ext_mem_host = false;
    }

    d->GetDeviceQueue(d->dev, d->queue_family, 0, &d->queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = d->queue_family,
    };
    r = d->CreateCommandPool(d->dev, &cpci, NULL, &d->cmd_pool);
    if (r != VK_SUCCESS) { bc_dev_unref(d); return bc_fail_vk(r, "vkCreateCommandPool"); }

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = sizeof(bc_vk_pc),
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    r = d->CreatePipelineLayout(d->dev, &plci, NULL, &d->pipe_layout);
    if (r != VK_SUCCESS) { bc_dev_unref(d); return bc_fail_vk(r, "vkCreatePipelineLayout"); }

    bc_queue *q = calloc(1, sizeof *q);
    if (!q) { bc_dev_unref(d); return bc_fail("out of memory"); }
    q->kind = BC_QUEUE;
    q->dev = bc_dev_ref(d);
    q->epoch_ns = bc_now_ns();

    *out_dev = bc_handle(d);
    *out_queue = bc_handle(q);
    fprintf(stderr, "llama-blood-vk: %s (wave%u, ext_mem_host=%d, prefer_gtt=%d, mem_types=%u)\n",
            p2.properties.deviceName, d->subgroup_size, d->has_ext_mem_host ? 1 : 0,
            d->prefer_gtt ? 1 : 0, d->mem_props.memoryTypeCount);
    for (uint32_t i = 0; i < d->mem_props.memoryTypeCount; i++) {
        uint32_t h = d->mem_props.memoryTypes[i].heapIndex;
        fprintf(stderr, "llama-blood-vk:   mt[%u] heap=%u (%.0f MiB) flags=0x%x\n",
                i, h, (double)d->mem_props.memoryHeaps[h].size / 1048576.0,
                d->mem_props.memoryTypes[i].propertyFlags);
    }
    return 0;
}

uint64_t bc_device_info(uint64_t dev, uint32_t what) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return 0;
    switch (what) {
        case 0: case 1: return d->total_mem;
        case 2: return atomic_load(&d->allocated);
        case 5: return (uint64_t)getpagesize();
        case 6: return 4;  // Vulkan r1 matmul_dec OUT_TILE
        case 7: return 32; // Vulkan matmul_pre PRE_R / PRE_O
        case 8: return bc_read_amdgpu_gtt_total();
        default: return 0;
    }
}

static int32_t bc_alloc_buf(bc_dev *d, uint64_t len, VkMemoryPropertyFlags req,
                            VkMemoryPropertyFlags pref, VkMemoryPropertyFlags avoid, bc_buf **out) {
    uint64_t alloc_len = len ? len : 16;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = alloc_len,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    VK_TRY(d->CreateBuffer(d->dev, &bci, NULL, &buf), "vkCreateBuffer");

    VkMemoryRequirements mr;
    d->GetBufferMemoryRequirements(d->dev, buf, &mr);

    // Ordered candidate memory types:
    // 1. req | pref without avoid (e.g., DEVICE_LOCAL non-cached)
    // 2. req without avoid (e.g., Write-Combined GTT, non-snooped full GPU bandwidth)
    // 3. req (any fallback, e.g., cached GTT / Lavapipe)
    int32_t cands[3];
    int n_cands = 0;
    int32_t m0 = bc_find_mem_type(&d->mem_props, mr.memoryTypeBits, req, pref, avoid);
    if (m0 >= 0) cands[n_cands++] = m0;
    int32_t m1 = bc_find_mem_type(&d->mem_props, mr.memoryTypeBits, req, 0, avoid);
    if (m1 >= 0 && m1 != m0) cands[n_cands++] = m1;
    int32_t m2 = bc_find_mem_type(&d->mem_props, mr.memoryTypeBits, req, 0, 0);
    if (m2 >= 0 && m2 != m0 && m2 != m1) cands[n_cands++] = m2;
    if (n_cands == 0) {
        d->DestroyBuffer(d->dev, buf, NULL);
        return bc_fail("no suitable Vulkan memory type");
    }

    VkMemoryAllocateFlagsInfo afi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &afi,
        .allocationSize = mr.size,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkResult r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    int32_t mt = -1;
    for (int ci = 0; ci < n_cands; ci++) {
        mt = cands[ci];
        mai.memoryTypeIndex = (uint32_t)mt;
        r = d->AllocateMemory(d->dev, &mai, NULL, &mem);
        if (r == VK_SUCCESS) break;
    }
    if (r != VK_SUCCESS) {
        d->DestroyBuffer(d->dev, buf, NULL);
        return bc_fail_vk(r, "vkAllocateMemory");
    }
    r = d->BindBufferMemory(d->dev, buf, mem, 0);
    if (r != VK_SUCCESS) {
        d->FreeMemory(d->dev, mem, NULL);
        d->DestroyBuffer(d->dev, buf, NULL);
        return bc_fail_vk(r, "vkBindBufferMemory");
    }

    void *mapped = NULL;
    if ((d->mem_props.memoryTypes[mt].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
        (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        r = d->MapMemory(d->dev, mem, 0, VK_WHOLE_SIZE, 0, &mapped);
        if (r != VK_SUCCESS) mapped = NULL;
    }

    VkBufferDeviceAddressInfo bdai = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = buf,
    };
    uint64_t bda = d->GetBufferDeviceAddress(d->dev, &bdai);

    bc_buf *b = calloc(1, sizeof *b);
    if (!b) {
        if (mapped) d->UnmapMemory(d->dev, mem);
        d->FreeMemory(d->dev, mem, NULL);
        d->DestroyBuffer(d->dev, buf, NULL);
        return bc_fail("out of memory");
    }
    *b = (bc_buf){
        .kind = BC_BUF,
        .dev = bc_dev_ref(d),
        .buf = buf,
        .mem = mem,
        .bda = bda,
        .len = len,
        .mapped = (uint8_t *)mapped,
        .mem_type = (uint32_t)mt,
    };
    atomic_fetch_add(&d->allocated, mr.size);
    *out = b;
    return 0;
}

// Try zero-copy host pointer import for UMA APUs (AMD Vega 11), falling back cleanly to copy upload.
static int32_t bc_try_import_host_map(bc_dev *d, void *m, size_t map_len, uint64_t file_len, bc_buf **out) {
    if (!d->has_ext_mem_host) return -1;
    if (((uintptr_t)m % d->host_align) != 0 || (map_len % d->host_align) != 0) return -1;

    VkMemoryHostPointerPropertiesEXT hp = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
    };
    if (d->GetMemoryHostPointerPropertiesEXT(d->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, m, &hp) != VK_SUCCESS) {
        return -1;
    }

    VkExternalMemoryBufferCreateInfo embci = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &embci,
        .size = map_len,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    if (d->CreateBuffer(d->dev, &bci, NULL, &buf) != VK_SUCCESS) return -1;

    VkMemoryRequirements mr;
    d->GetBufferMemoryRequirements(d->dev, buf, &mr);
    uint32_t bits = mr.memoryTypeBits & hp.memoryTypeBits;
    int32_t mt = -1;
    if (d->prefer_gtt) {
        mt = bc_find_mem_type(&d->mem_props, bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                              0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (mt < 0) mt = bc_find_mem_type(&d->mem_props, bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                          0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    } else {
        mt = bc_find_mem_type(&d->mem_props, bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    }
    if (mt < 0) mt = bc_find_mem_type(&d->mem_props, bits, 0, 0, 0);
    if (mt < 0 || mr.size > map_len) {
        d->DestroyBuffer(d->dev, buf, NULL);
        return -1;
    }

    VkImportMemoryHostPointerInfoEXT import_info = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        .pHostPointer = m,
    };
    VkMemoryAllocateFlagsInfo afi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .pNext = &import_info,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &afi,
        .allocationSize = map_len,
        .memoryTypeIndex = (uint32_t)mt,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (d->AllocateMemory(d->dev, &mai, NULL, &mem) != VK_SUCCESS) {
        d->DestroyBuffer(d->dev, buf, NULL);
        return -1;
    }
    if (d->BindBufferMemory(d->dev, buf, mem, 0) != VK_SUCCESS) {
        d->FreeMemory(d->dev, mem, NULL);
        d->DestroyBuffer(d->dev, buf, NULL);
        return -1;
    }

    VkBufferDeviceAddressInfo bdai = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = buf,
    };
    uint64_t bda = d->GetBufferDeviceAddress(d->dev, &bdai);
    bc_buf *b = calloc(1, sizeof *b);
    if (!b) {
        d->FreeMemory(d->dev, mem, NULL);
        d->DestroyBuffer(d->dev, buf, NULL);
        return -1;
    }
    *b = (bc_buf){
        .kind = BC_BUF,
        .dev = bc_dev_ref(d),
        .buf = buf,
        .mem = mem,
        .bda = bda,
        .len = file_len,
        .file_map = (uint8_t *)m,
        .file_map_len = map_len,
        .is_imported_host = true,
        .is_readonly = true,
        .mem_type = (uint32_t)mt,
    };
    atomic_fetch_add(&d->allocated, map_len);
    *out = b;
    return 0;
}

static int32_t bc_alloc_gpu_buf(bc_dev *d, uint64_t len, bc_buf **out) {
    if (d->prefer_gtt) {
        // Pure Write-Combined GTT (e.g. RADV mt[2]: HOST_VISIBLE | HOST_COHERENT, no DEVICE_LOCAL,
        // no HOST_CACHED) avoids the 256 MiB VRAM carve-out while keeping full un-snooped GPU bandwidth
        // and allowing direct host pread without staging DMA buffers.
        if (bc_alloc_buf(d, len,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         0,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                         out) == 0) {
            return 0;
        }
        return bc_alloc_buf(d, len,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                            0,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                            out);
    }
    // Discrete GPUs / large-VRAM APUs / Lavapipe: prefer pure DEVICE_LOCAL via staged DMA upload,
    // falling back cleanly to HOST_VISIBLE non-cached WC GTT (or Lavapipe HOST_VISIBLE).
    if (bc_alloc_buf(d, len,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                     0,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, out) == 0) {
        return 0;
    }
    return bc_alloc_buf(d, len,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                        VK_MEMORY_PROPERTY_HOST_CACHED_BIT, out);
}

static int32_t bc_staging_transfer(bc_dev *d, bc_buf *dev_buf, uint64_t off, uint8_t *host_ptr, size_t len, bool to_device) {
    if (len == 0) return 0;
    const size_t chunk_cap = len < (16u * 1024u * 1024u) ? len : (16u * 1024u * 1024u);
    bc_buf *stg = NULL;
    VkMemoryPropertyFlags pref = to_device ? 0 : VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    VkMemoryPropertyFlags avoid = d->prefer_gtt ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0;
    if (bc_alloc_buf(d, chunk_cap,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     pref, avoid, &stg) != 0) {
        return -1;
    }
    if (!stg->mapped) {
        bc_release(bc_handle(stg));
        return bc_fail("staging buffer is not host-visible");
    }
    size_t done = 0;
    int32_t rc = 0;
    while (done < len) {
        size_t n = len - done;
        if (n > chunk_cap) n = chunk_cap;
        if (to_device) memcpy(stg->mapped, host_ptr + done, n);
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        rc = bc_alloc_oneshot_cmd(d, &cmd);
        if (rc != 0) break;
        VkBufferCopy region = {
            .srcOffset = to_device ? 0 : (off + done),
            .dstOffset = to_device ? (off + done) : 0,
            .size = n,
        };
        d->CmdCopyBuffer(cmd, to_device ? stg->buf : dev_buf->buf, to_device ? dev_buf->buf : stg->buf, 1, &region);
        rc = bc_submit_oneshot(d, cmd);
        bc_free_cmd(d, cmd);
        if (rc != 0) break;
        if (!to_device) memcpy(host_ptr + done, stg->mapped, n);
        done += n;
    }
    bc_release(bc_handle(stg));
    return rc;
}

static int32_t bc_zero_device_buf(bc_dev *d, bc_buf *b) {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (bc_alloc_oneshot_cmd(d, &cmd) != 0) return -1;
    d->CmdFillBuffer(cmd, b->buf, 0, VK_WHOLE_SIZE, 0);
    int32_t rc = bc_submit_oneshot(d, cmd);
    bc_free_cmd(d, cmd);
    return rc;
}

int32_t bc_map_file(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("not a device");
    char p[4096];
    if (path_len >= sizeof p) return bc_fail("path too long");
    memcpy(p, path, path_len);
    p[path_len] = 0;

    int fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return bc_fail(strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return bc_fail("cannot stat model file");
    }
    size_t align = (size_t)getpagesize();
    if (d->has_ext_mem_host && d->host_align > align) align = (size_t)d->host_align;
    size_t map_len = ((size_t)st.st_size + align - 1) & ~(align - 1);
    void *m = mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, 0);
    int map_errno = errno;
    close(fd);
    if (m == MAP_FAILED) return bc_fail(strerror(map_errno));

    bc_buf *b = NULL;
    const char *want_zc = getenv("LLAMA_BLOOD_VK_ZERO_COPY");
    if (want_zc && strcmp(want_zc, "1") == 0 &&
        bc_try_import_host_map(d, m, map_len, (uint64_t)st.st_size, &b) == 0) {
        fprintf(stderr, "llama-blood-vk: loaded %.1f MiB (zero-copy, mt=%u flags=0x%x)\n",
                (double)st.st_size / 1048576.0, b->mem_type, d->mem_props.memoryTypes[b->mem_type].propertyFlags);
        *out_buf = bc_handle(b);
        *out_file_len = (uint64_t)st.st_size;
        return 0;
    }

    if (bc_alloc_gpu_buf(d, map_len, &b) != 0) {
        munmap(m, map_len);
        return -1;
    }
    b->is_readonly = true;
    int32_t up_rc = 0;
    if (b->mapped) {
        memcpy(b->mapped, m, (size_t)st.st_size);
    } else {
        up_rc = bc_staging_transfer(d, b, 0, (uint8_t *)m, (size_t)st.st_size, true);
    }
    munmap(m, map_len);
    if (up_rc != 0) {
        bc_release(bc_handle(b));
        return -1;
    }
    fprintf(stderr, "llama-blood-vk: loaded %.1f MiB (%s, mt=%u flags=0x%x)\n",
            (double)st.st_size / 1048576.0, b->mapped ? "host-copy" : "device-local-dma",
            b->mem_type, d->mem_props.memoryTypes[b->mem_type].propertyFlags);
    *out_buf = bc_handle(b);
    *out_file_len = (uint64_t)st.st_size;
    return 0;
}

int32_t bc_load_file_slices(uint64_t dev, const uint8_t *path, size_t path_len,
                            const uint64_t *src_offs, size_t src_n,
                            const uint64_t *dst_offs, size_t dst_n,
                            const uint64_t *lens, size_t len_n,
                            uint64_t total_bytes, uint64_t *out_buf) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("not a device");
    if (src_n != dst_n || src_n != len_n || total_bytes == 0) {
        return bc_fail("invalid slice specification");
    }
    char p[4096];
    if (path_len >= sizeof p) return bc_fail("path too long");
    memcpy(p, path, path_len);
    p[path_len] = 0;

    int fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return bc_fail(strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return bc_fail("cannot stat model file");
    }
    uint64_t flen = (uint64_t)st.st_size;
    for (size_t i = 0; i < src_n; i++) {
        if (src_offs[i] > flen || lens[i] > flen - src_offs[i]) {
            close(fd);
            return bc_fail("shard slice source range out of bounds");
        }
        if (dst_offs[i] > total_bytes || lens[i] > total_bytes - dst_offs[i]) {
            close(fd);
            return bc_fail("shard slice destination range out of bounds");
        }
    }

    size_t buf_len = (size_t)((total_bytes + 63ull) & ~63ull);
    bc_buf *b = NULL;
    if (bc_alloc_gpu_buf(d, buf_len, &b) != 0) {
        close(fd);
        return -1;
    }
    b->is_readonly = true;

    int32_t rc = 0;
    if (b->mapped) {
        for (size_t i = 0; i < src_n && rc == 0; i++) {
            uint64_t done = 0;
            while (done < lens[i]) {
                ssize_t r = pread(fd, b->mapped + dst_offs[i] + done, (size_t)(lens[i] - done),
                                  (off_t)(src_offs[i] + done));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    rc = bc_fail(strerror(errno));
                    break;
                }
                if (r == 0) {
                    rc = bc_fail("unexpected EOF reading shard slices");
                    break;
                }
                done += (uint64_t)r;
            }
            if (lens[i] > 0) {
                (void)posix_fadvise(fd, (off_t)src_offs[i], (off_t)lens[i], POSIX_FADV_DONTNEED);
            }
        }
    } else {
        const size_t chunk_cap = 32u * 1024u * 1024u;
        bc_buf *stg = NULL;
        if (bc_alloc_buf(d, chunk_cap,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         0, 0, &stg) != 0) {
            close(fd);
            bc_release(bc_handle(b));
            return -1;
        }
        for (size_t i = 0; i < src_n && rc == 0; i++) {
            uint64_t done = 0;
            while (done < lens[i]) {
                size_t n = (size_t)(lens[i] - done);
                if (n > chunk_cap) n = chunk_cap;
                size_t got = 0;
                while (got < n) {
                    ssize_t r = pread(fd, stg->mapped + got, n - got,
                                      (off_t)(src_offs[i] + done + got));
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        rc = bc_fail(strerror(errno));
                        break;
                    }
                    if (r == 0) {
                        rc = bc_fail("unexpected EOF reading shard slices");
                        break;
                    }
                    got += (size_t)r;
                }
                if (rc != 0) break;
                (void)posix_fadvise(fd, (off_t)(src_offs[i] + done), (off_t)n, POSIX_FADV_DONTNEED);
                VkCommandBuffer cmd = VK_NULL_HANDLE;
                rc = bc_alloc_oneshot_cmd(d, &cmd);
                if (rc != 0) break;
                VkBufferCopy region = {
                    .srcOffset = 0,
                    .dstOffset = dst_offs[i] + done,
                    .size = n,
                };
                d->CmdCopyBuffer(cmd, stg->buf, b->buf, 1, &region);
                rc = bc_submit_oneshot(d, cmd);
                bc_free_cmd(d, cmd);
                if (rc != 0) break;
                done += n;
            }
        }
        bc_release(bc_handle(stg));
    }
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    if (rc != 0) {
        bc_release(bc_handle(b));
        return -1;
    }
    fprintf(stderr, "llama-blood-vk: loaded shard %.1f MiB (%zu tensors, %s, mt=%u flags=0x%x)\n",
            (double)total_bytes / 1048576.0, src_n, b->mapped ? "host-copy" : "device-local-dma",
            b->mem_type, d->mem_props.memoryTypes[b->mem_type].propertyFlags);
    *out_buf = bc_handle(b);
    return 0;
}

uint64_t bc_buffer_bda(uint64_t buf) {
    bc_buf *b = bc_get(buf, BC_BUF);
    return b ? b->bda : 0ull;
}

// Loads file slices into page-aligned host RAM and imports zero-copy into Vulkan via
// VK_EXT_external_memory_host (amdgpu userptr on APUs). Falls back to bc_load_file_slices
// when VK_EXT_external_memory_host is unavailable (e.g. Lavapipe CI).
int32_t bc_load_host_slices(uint64_t dev, const uint8_t *path, size_t path_len,
                            const uint64_t *src_offs, size_t src_n,
                            const uint64_t *dst_offs, size_t dst_n,
                            const uint64_t *lens, size_t len_n,
                            uint64_t total_bytes, uint64_t *out_buf) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("not a device");
    if (!d->has_ext_mem_host) {
        return bc_load_file_slices(dev, path, path_len, src_offs, src_n, dst_offs, dst_n, lens, len_n, total_bytes, out_buf);
    }
    if (src_n != dst_n || src_n != len_n || total_bytes == 0) {
        return bc_fail("invalid host slice specification");
    }
    char p[4096];
    if (path_len >= sizeof p) return bc_fail("path too long");
    memcpy(p, path, path_len);
    p[path_len] = 0;

    int fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return bc_fail(strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return bc_fail("cannot stat model file");
    }
    uint64_t flen = (uint64_t)st.st_size;
    for (size_t i = 0; i < src_n; i++) {
        if (src_offs[i] > flen || lens[i] > flen - src_offs[i] ||
            dst_offs[i] > total_bytes || lens[i] > total_bytes - dst_offs[i]) {
            close(fd);
            return bc_fail("host slice out of bounds");
        }
    }

    size_t align = (size_t)getpagesize();
    if (d->host_align > align) align = (size_t)d->host_align;
    size_t alloc_len = (size_t)((total_bytes + (uint64_t)align - 1ull) & ~((uint64_t)align - 1ull));
    void *mem = NULL;
    if (posix_memalign(&mem, align, alloc_len) != 0 || !mem) {
        close(fd);
        return bc_fail("posix_memalign failed for host expert bank");
    }
    for (size_t i = 0; i < src_n; i++) {
        uint64_t done = 0;
        while (done < lens[i]) {
            ssize_t n = pread(fd, (uint8_t *)mem + dst_offs[i] + done, (size_t)(lens[i] - done), (off_t)(src_offs[i] + done));
            if (n < 0) {
                if (errno == EINTR) continue;
                int e = errno;
                free(mem);
                close(fd);
                return bc_fail(strerror(e));
            }
            if (n == 0) {
                free(mem);
                close(fd);
                return bc_fail("unexpected EOF reading host expert slices");
            }
            done += (uint64_t)n;
        }
        (void)posix_fadvise(fd, (off_t)src_offs[i], (off_t)lens[i], POSIX_FADV_DONTNEED);
    }
    close(fd);

    bc_buf *b = NULL;
    if (bc_try_import_host_map(d, mem, alloc_len, total_bytes, &b) != 0) {
        free(mem);
        return bc_fail("VK_EXT_external_memory_host import failed for host expert bank");
    }
    b->is_malloc_host = true;
    fprintf(stderr, "llama-blood-vk: loaded host-ram %.1f MiB (%zu tensors, zero-copy userptr, mt=%u)\n",
            (double)total_bytes / 1048576.0, src_n, b->mem_type);
    *out_buf = bc_handle(b);
    return 0;
}

int32_t bc_file_open(const uint8_t *path, size_t path_len, uint64_t *out_file, uint64_t *out_len) {
    char p[4096];
    if (path_len >= sizeof p) return bc_fail("path too long");
    memcpy(p, path, path_len);
    p[path_len] = 0;
    int fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return bc_fail(strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return bc_fail("cannot stat file");
    }
    size_t align = (size_t)getpagesize();
    size_t map_len = ((size_t)st.st_size + align - 1) & ~(align - 1);
    void *m = mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, 0);
    int map_errno = errno;
    close(fd);
    if (m == MAP_FAILED) return bc_fail(strerror(map_errno));
    (void)madvise(m, map_len, MADV_RANDOM);
    bc_file *f = calloc(1, sizeof *f);
    if (!f) {
        munmap(m, map_len);
        return bc_fail("out of memory");
    }
    f->kind = BC_FILE;
    f->map = (uint8_t *)m;
    f->map_len = map_len;
    f->file_len = (uint64_t)st.st_size;
    *out_file = bc_handle(f);
    *out_len = f->file_len;
    return 0;
}

void bc_file_close(uint64_t handle) {
    bc_file *f = bc_get(handle, BC_FILE);
    if (!f) return;
    if (f->map) munmap(f->map, f->map_len);
    f->kind = 0;
    free(f);
}

int32_t bc_file_prefetch(uint64_t handle, const uint64_t *src_offs, size_t src_n,
                         const uint64_t *lens, size_t len_n) {
    bc_file *f = bc_get(handle, BC_FILE);
    if (!f) return bc_fail("invalid file handle");
    if (src_n != len_n) return bc_fail("prefetch length mismatch");
    size_t page = (size_t)getpagesize();
    for (size_t i = 0; i < src_n; i++) {
        if (lens[i] == 0 || src_offs[i] >= f->file_len) continue;
        uint64_t end = src_offs[i] + lens[i];
        if (end > f->file_len) end = f->file_len;
        size_t a0 = (size_t)(src_offs[i] & ~((uint64_t)page - 1ull));
        size_t a1 = (size_t)((end + (uint64_t)page - 1ull) & ~((uint64_t)page - 1ull));
        if (a1 > f->map_len) a1 = f->map_len;
        if (a1 > a0) (void)madvise(f->map + a0, a1 - a0, MADV_WILLNEED);
    }
    return 0;
}

static int32_t bc_ensure_exp_stg(bc_dev *d, size_t cap) {
    if (d->exp_stg_buf && d->exp_stg_len >= cap) return 0;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = cap,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    VK_TRY(d->CreateBuffer(d->dev, &bci, NULL, &buf), "vkCreateBuffer(exp_stg)");
    VkMemoryRequirements mr;
    d->GetBufferMemoryRequirements(d->dev, buf, &mr);
    int32_t mt = bc_find_mem_type(&d->mem_props, mr.memoryTypeBits,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                  VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt < 0) {
        mt = bc_find_mem_type(&d->mem_props, mr.memoryTypeBits,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                              0, 0);
    }
    if (mt < 0) {
        d->DestroyBuffer(d->dev, buf, NULL);
        return bc_fail("no host-visible memory type for expert staging");
    }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (d->AllocateMemory(d->dev, &mai, NULL, &mem) != VK_SUCCESS) {
        d->DestroyBuffer(d->dev, buf, NULL);
        return bc_fail("vkAllocateMemory(exp_stg) failed");
    }
    if (d->BindBufferMemory(d->dev, buf, mem, 0) != VK_SUCCESS) {
        d->FreeMemory(d->dev, mem, NULL);
        d->DestroyBuffer(d->dev, buf, NULL);
        return bc_fail("vkBindBufferMemory(exp_stg) failed");
    }
    void *ptr = NULL;
    if (d->MapMemory(d->dev, mem, 0, cap, 0, &ptr) != VK_SUCCESS) {
        d->FreeMemory(d->dev, mem, NULL);
        d->DestroyBuffer(d->dev, buf, NULL);
        return bc_fail("vkMapMemory(exp_stg) failed");
    }
    d->exp_stg_buf = buf;
    d->exp_stg_mem = mem;
    d->exp_stg_ptr = (uint8_t *)ptr;
    d->exp_stg_len = cap;
    return 0;
}

int32_t bc_file_copy_to_buf(uint64_t file_handle, uint64_t dst_buf,
                            const uint64_t *src_offs, size_t src_n,
                            const uint64_t *dst_offs, size_t dst_n,
                            const uint64_t *lens, size_t len_n) {
    bc_file *f = bc_get(file_handle, BC_FILE);
    bc_buf *b = bc_get(dst_buf, BC_BUF);
    if (!f || !b) return bc_fail("bc_file_copy_to_buf invalid handle");
    if (src_n != dst_n || src_n != len_n) return bc_fail("bc_file_copy_to_buf slice mismatch");
    if (b->is_readonly) return bc_fail("destination buffer is read-only");
    if (src_n == 0) return 0;

    for (size_t i = 0; i < src_n; i++) {
        if (src_offs[i] > f->file_len || lens[i] > f->file_len - src_offs[i]) {
            return bc_fail("expert copy source out of bounds");
        }
        if (dst_offs[i] > b->len || lens[i] > b->len - dst_offs[i]) {
            return bc_fail("expert copy dest out of bounds");
        }
    }

    if (b->mapped) {
        for (size_t i = 0; i < src_n; i++) {
            if (lens[i] > 0) memcpy(b->mapped + dst_offs[i], f->map + src_offs[i], (size_t)lens[i]);
        }
        return 0;
    }

    bc_dev *d = b->dev;
    const size_t stg_cap = 16u * 1024u * 1024u;
    if (bc_ensure_exp_stg(d, stg_cap) != 0) return -1;

    VkBufferCopy regions[256];
    uint32_t n_reg = 0;
    size_t stg_used = 0;

    for (size_t i = 0; i < src_n; i++) {
        uint64_t rem = lens[i];
        uint64_t so = src_offs[i];
        uint64_t doff = dst_offs[i];
        while (rem > 0) {
            if (stg_used == stg_cap || n_reg == 256) {
                VkCommandBuffer cmd = VK_NULL_HANDLE;
                int32_t rc = bc_alloc_oneshot_cmd(d, &cmd);
                if (rc != 0) return rc;
                d->CmdCopyBuffer(cmd, d->exp_stg_buf, b->buf, n_reg, regions);
                rc = bc_submit_oneshot(d, cmd);
                bc_free_cmd(d, cmd);
                if (rc != 0) return rc;
                n_reg = 0;
                stg_used = 0;
            }
            size_t avail = stg_cap - stg_used;
            size_t take = rem < (uint64_t)avail ? (size_t)rem : avail;
            memcpy(d->exp_stg_ptr + stg_used, f->map + so, take);
            regions[n_reg++] = (VkBufferCopy){
                .srcOffset = stg_used,
                .dstOffset = doff,
                .size = take,
            };
            stg_used += take;
            so += take;
            doff += take;
            rem -= take;
        }
    }
    if (n_reg > 0) {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        int32_t rc = bc_alloc_oneshot_cmd(d, &cmd);
        if (rc != 0) return rc;
        d->CmdCopyBuffer(cmd, d->exp_stg_buf, b->buf, n_reg, regions);
        rc = bc_submit_oneshot(d, cmd);
        bc_free_cmd(d, cmd);
        if (rc != 0) return rc;
    }
    return 0;
}

int32_t bc_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("not a device");
    bc_buf *b = NULL;
    if (len >= 1048576) {
        if (bc_alloc_gpu_buf(d, len, &b) != 0) {
            return -1;
        }
    } else if (d->prefer_gtt) {
        // On small-VRAM unified APUs keep all scratch/small buffers out of VRAM too:
        // > 64 KiB -> pure WC GTT; <= 64 KiB -> cached pure GTT for fast CPU readback.
        VkMemoryPropertyFlags pref = len <= 65536 ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0;
        VkMemoryPropertyFlags avoid = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                      (len > 65536 ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0);
        if (bc_alloc_buf(d, len,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         pref, avoid, &b) != 0) {
            return -1;
        }
    } else {
        VkMemoryPropertyFlags avoid = len > 65536 ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0;
        if (bc_alloc_buf(d, len,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, avoid, &b) != 0) {
            return -1;
        }
    }
    if (len > 0) {
        if (b->mapped) {
            memset(b->mapped, 0, len);
        } else if (bc_zero_device_buf(d, b) != 0) {
            bc_release(bc_handle(b));
            return -1;
        }
    }
    *out_buf = bc_handle(b);
    return 0;
}

int32_t bc_buffer_write(uint64_t buf, uint64_t off, const uint8_t *src, size_t len) {
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b) return bc_fail("buffer write without a buffer");
    if (off > b->len || len > b->len - off) return bc_fail("buffer write out of range");
    if (b->is_readonly) return bc_fail("a mapped file is read-only");
    if (len == 0) return 0;
    if (b->mapped) {
        memcpy(b->mapped + off, src, len);
        return 0;
    }
    return bc_staging_transfer(b->dev, b, off, (uint8_t *)src, len, true);
}

int32_t bc_buffer_read(uint64_t buf, uint64_t off, uint8_t *dst, size_t len) {
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b) return bc_fail("buffer read without a buffer");
    if (off > b->len || len > b->len - off) return bc_fail("buffer read out of range");
    if (len == 0) return 0;
    if (b->file_map) {
        memcpy(dst, b->file_map + off, len);
        return 0;
    }
    if (b->mapped) {
        VkMemoryPropertyFlags pf = b->dev->mem_props.memoryTypes[b->mem_type].propertyFlags;
        if ((pf & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) || len <= 16384) {
            memcpy(dst, b->mapped + off, len);
            return 0;
        }
        // Large CPU readbacks from uncached Write-Combined GTT (e.g. 607 KiB logits or 4 MiB
        // prefill hidden state) are ~50 MB/s via direct memcpy; copy via cached staging instead.
        return bc_staging_transfer(b->dev, b, off, dst, len, false);
    }
    return bc_staging_transfer(b->dev, b, off, dst, len, false);
}

int32_t bc_buffer_copy(uint64_t dst, uint64_t doff, uint64_t src, uint64_t soff, uint64_t len) {
    bc_buf *d = bc_get(dst, BC_BUF), *s = bc_get(src, BC_BUF);
    if (!d || !s) return bc_fail("buffer copy without a buffer");
    if (doff > d->len || len > d->len - doff) return bc_fail("buffer copy out of range of the destination");
    if (soff > s->len || len > s->len - soff) return bc_fail("buffer copy out of range of the source");
    if (d->is_readonly) return bc_fail("a mapped file is read-only");
    if (len == 0 || (d == s && doff == soff)) return 0;
    const uint8_t *src_ptr = s->file_map ? s->file_map : s->mapped;
    if (d->mapped && src_ptr) {
        memmove(d->mapped + doff, src_ptr + soff, len);
        return 0;
    }
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (bc_alloc_oneshot_cmd(d->dev, &cmd) != 0) return -1;
    VkBufferCopy region = { .srcOffset = soff, .dstOffset = doff, .size = len };
    d->dev->CmdCopyBuffer(cmd, s->buf, d->buf, 1, &region);
    int32_t rc = bc_submit_oneshot(d->dev, cmd);
    bc_free_cmd(d->dev, cmd);
    return rc;
}

int32_t bc_disk_free(const uint8_t *path, size_t path_len, uint64_t *out_bytes) {
    char p[4096];
    if (path_len >= sizeof p) return bc_fail("path too long");
    memcpy(p, path, path_len);
    p[path_len] = 0;
    struct statvfs v;
    if (statvfs(p, &v) != 0) return bc_fail(strerror(errno));
    *out_bytes = (uint64_t)v.f_bavail * (uint64_t)v.f_frsize;
    return 0;
}

int32_t bc_library_new(uint64_t dev, uint64_t *out_lib) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("not a device");
#if BC_VK_HAVE_KERNELS
    bc_lib *l = calloc(1, sizeof *l);
    if (!l) return bc_fail("out of memory");
    l->kind = BC_LIB;
    l->dev = bc_dev_ref(d);
    atomic_store(&l->refs, 1);
    *out_lib = bc_handle(l);
    return 0;
#else
    (void)out_lib;
    return bc_fail("built without Vulkan SPIR-V kernels: run tools/build_vulkan.sh, then build again");
#endif
}

static int bc_kernel_contract(const char *s, const uint32_t consts[5], uint32_t *words_mask,
                              uint32_t *primary_u, uint32_t *secondary_u,
                              uint32_t *req_tx, uint32_t *req_ty, uint32_t *req_tz) {
    *req_ty = 1; *req_tz = 1;
    *secondary_u = 255;
    if (strncmp(s, "mul_mm_pre_", 11) == 0) { *words_mask = 1u << 3; *primary_u = 3; *req_tx = 256; return 1; }
    if (strncmp(s, "mul_mm_dec_", 11) == 0) {
        *words_mask = 1u << 3; *primary_u = 3;
        size_t len = strlen(s);
        if (len >= 3 && strcmp(s + len - 3, "_r1") == 0) *req_tx = 128;
        else if (len >= 4 && strcmp(s + len - 4, "_r16") == 0) *req_tx = 256;
        else if (len >= 3 && strcmp(s + len - 3, "_r8") == 0)
            *req_tx = (strncmp(s + 11, "q4_0_", 5) == 0 || strncmp(s + 11, "q4_1_", 5) == 0) ? 512 : 256;
        else return 0;
        return 1;
    }
    if (strncmp(s, "embed_", 6) == 0) { *words_mask = 1u << 3; *primary_u = 3; *req_tx = 256; return 1; }
    if (strcmp(s, "rms_norm") == 0) { *words_mask = 1u << 3; *primary_u = 3; *req_tx = 256; return 1; }
    if (strcmp(s, "add_rms_norm") == 0) { *words_mask = 1u << 4; *primary_u = 4; *req_tx = 256; return 1; }
    if (strncmp(s, "rope_q", 6) == 0) { *words_mask = 1u << 4; *primary_u = 4; *req_tx = 64; return 1; }
    if (strncmp(s, "kv_store", 8) == 0) { *words_mask = 1u << 7; *primary_u = 7; *req_tx = 64; return 1; }
    if (strcmp(s, "swiglu") == 0 || strcmp(s, "add") == 0) { *words_mask = 1u << 3; *primary_u = 3; *req_tx = 256; return 1; }
    if (strcmp(s, "argmax") == 0) { *words_mask = 1u << 2; *primary_u = 2; *req_tx = 1024; return 1; }
    if (strncmp(s, "attn_prefix_", 12) == 0) { *words_mask = 1u << 5; *primary_u = 5; *req_tx = consts[3]; return consts[3] > 0; }
    if (strcmp(s, "attn_merge") == 0) { *words_mask = 1u << 3; *primary_u = 3; *req_tx = consts[3] / 4; return consts[3] >= 4; }
    if (strncmp(s, "attn_tail_", 10) == 0) { *words_mask = 1u << 5; *primary_u = 5; *req_tx = 128; return 1; }
    if (strncmp(s, "attn_prefill_", 13) == 0) { *words_mask = (1u << 4) | (1u << 5); *primary_u = 4; *secondary_u = 5; *req_tx = consts[3]; return consts[3] > 0; }
    if (strcmp(s, "bert_embed_add") == 0) { *words_mask = 1u << 3; *primary_u = 3; *req_tx = 256; return 1; }
    if (strcmp(s, "bert_embed_add_batch") == 0) { *words_mask = 1u << 4; *primary_u = 4; *req_tx = 256; return 1; }
    if (strcmp(s, "layer_norm") == 0) { *words_mask = 1u << 4; *primary_u = 4; *req_tx = 256; return 1; }
    if (strcmp(s, "add_layer_norm") == 0) { *words_mask = 1u << 6; *primary_u = 6; *req_tx = 256; return 1; }
    if (strcmp(s, "add_bias") == 0 || strcmp(s, "add_bias_gelu") == 0) { *words_mask = 1u << 2; *primary_u = 2; *req_tx = 256; return 1; }
    if (strcmp(s, "attn_bidir") == 0) { *words_mask = 1u << 4; *primary_u = 4; *req_tx = 64; return 1; }
    if (strcmp(s, "attn_bidir_batch") == 0) { *words_mask = 1u << 5; *primary_u = 5; *req_tx = 64; return 1; }
    if (strcmp(s, "gather_rows") == 0) { *words_mask = 1u << 3; *primary_u = 3; *req_tx = 256; return 1; }
    if (strcmp(s, "moe_router_f32") == 0) { *words_mask = 1u << 3; *primary_u = 3; *req_tx = 64; return 1; }
    if (strcmp(s, "moe_topk_softmax") == 0) { *words_mask = 1u << 3; *primary_u = 3; *req_tx = 128; return 1; }
    if (strncmp(s, "moe_gate_up_swiglu_", 19) == 0) { *words_mask = 1u << 5; *primary_u = 5; *req_tx = 128; return 1; }
    if (strncmp(s, "moe_down_reduce_", 16) == 0) { *words_mask = 1u << 5; *primary_u = 5; *req_tx = 128; return 1; }
    if (strcmp(s, "moe_reduce_k") == 0) { *words_mask = 1u << 3; *primary_u = 3; *req_tx = 256; return 1; }
    if (strcmp(s, "moe_gather_rows") == 0) { *words_mask = 1u << 3; *primary_u = 3; *req_tx = 256; return 1; }
    if (strcmp(s, "moe_scatter_add_rows") == 0) { *words_mask = 1u << 4; *primary_u = 4; *req_tx = 256; return 1; }
    if (strcmp(s, "moe_zero") == 0) { *words_mask = 1u << 1; *primary_u = 1; *req_tx = 256; return 1; }
    return 0;
}

int32_t bc_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                        const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    bc_dev *d = bc_get(dev, BC_DEV);
    bc_lib *l = bc_get(lib, BC_LIB);
    if (!d || !l) return bc_fail("pipeline without a device or a library");
    char s[128];
    if (name_len >= sizeof s) return bc_fail("kernel name too long");
    memcpy(s, name, name_len);
    s[name_len] = 0;
    if (n_consts > 5) return bc_fail("a kernel takes at most 5 constants");
    uint32_t c_vals[7] = {0};
    if (n_consts) memcpy(c_vals, consts, n_consts * 4);
    c_vals[6] = (c_vals[4] >> 31) & 1u; // FC_KV_Q8 packed in high bit of chunk
    c_vals[4] &= 0x7FFFFFFFu;
    c_vals[5] = c_vals[3] >= 4 ? c_vals[3] / 4 : 1; // local_size_x_id=5 for attn_merge

    uint32_t words_mask = 0, primary_u = 0, secondary_u = 255, req_tx = 0, req_ty = 1, req_tz = 1;
    if (!bc_kernel_contract(s, c_vals, &words_mask, &primary_u, &secondary_u, &req_tx, &req_ty, &req_tz)) {
        char what[192];
        snprintf(what, sizeof what, "unknown Vulkan kernel contract for %s", s);
        return bc_fail(what);
    }

#if BC_VK_HAVE_KERNELS
    const bc_spv_entry *entry = NULL;
    for (size_t i = 0; i < bc_spv_count; i++) {
        if (strcmp(bc_spv_table[i].name, s) == 0) {
            entry = &bc_spv_table[i];
            break;
        }
    }
    if (!entry) {
        char what[192];
        snprintf(what, sizeof what, "no Vulkan SPIR-V kernel named %s", s);
        return bc_fail(what);
    }

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = entry->word_count * sizeof(uint32_t),
        .pCode = entry->words,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    VK_TRY(d->CreateShaderModule(d->dev, &smci, NULL, &mod), "vkCreateShaderModule");

    VkSpecializationMapEntry map_entries[7];
    for (uint32_t i = 0; i < 7; i++) {
        map_entries[i] = (VkSpecializationMapEntry){ .constantID = i, .offset = i * 4, .size = 4 };
    }
    VkSpecializationInfo spec = {
        .mapEntryCount = 7,
        .pMapEntries = map_entries,
        .dataSize = sizeof(c_vals),
        .pData = c_vals,
    };
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main",
            .pSpecializationInfo = &spec,
        },
        .layout = d->pipe_layout,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r = d->CreateComputePipelines(d->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);
    d->DestroyShaderModule(d->dev, mod, NULL);
    if (r != VK_SUCCESS) return bc_fail_vk(r, "vkCreateComputePipelines");

    bc_pipe *p = calloc(1, sizeof *p);
    if (!p) {
        d->DestroyPipeline(d->dev, pipe, NULL);
        return bc_fail("out of memory");
    }
    p->kind = BC_PIPE;
    p->lib = l;
    p->pipe = pipe;
    p->req_tx = req_tx; p->req_ty = req_ty; p->req_tz = req_tz;
    p->words_mask = words_mask;
    p->primary_u_slot = primary_u;
    p->secondary_u_slot = secondary_u;
    snprintf(p->name, sizeof p->name, "%s", s);
    memcpy(p->consts, c_vals, 5 * sizeof(uint32_t));
    atomic_fetch_add(&l->refs, 1);
    *out_pipe = bc_handle(p);
    return 0;
#else
    (void)out_pipe;
    return bc_fail("built without Vulkan SPIR-V kernels");
#endif
}

uint64_t bc_pipeline_info(uint64_t pipe, uint32_t what) {
    bc_pipe *p = bc_get(pipe, BC_PIPE);
    if (!p) return 0;
    bc_dev *d = p->lib->dev;
    return what == 0 ? d->max_wg_invocations : what == 1 ? d->subgroup_size : 0;
}

int32_t bc_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set) {
    (void)dev; (void)queue; (void)bufs; (void)n;
    *out_set = 0;
    return 0;
}

int32_t bc_cb_begin(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc) {
    bc_queue *q = bc_get(queue, BC_QUEUE);
    if (!q) return bc_fail("not a queue");
    bc_dev *d = q->dev;

    bc_cb *c = calloc(1, sizeof *c);
    bc_enc *e = calloc(1, sizeof *e);
    if (!c || !e) { free(c); free(e); return bc_fail("out of memory"); }
    c->kind = BC_CB;
    c->queue = q;
    e->kind = BC_ENC;
    e->cb = c;

    bool reused = false;
    pthread_mutex_lock(&d->queue_lock);
    if (!q->cache_busy && q->cached_cmd && q->cached_fence) {
        q->cache_busy = true;
        c->cmd = q->cached_cmd;
        c->fence = q->cached_fence;
        c->from_pool = true;
        reused = true;
    }
    pthread_mutex_unlock(&d->queue_lock);

    if (reused) {
        VkResult r = d->ResetFences(d->dev, 1, &c->fence);
        if (r == VK_SUCCESS) r = d->ResetCommandBuffer(c->cmd, 0);
        if (r == VK_SUCCESS) {
            VkCommandBufferBeginInfo bi = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            };
            r = d->BeginCommandBuffer(c->cmd, &bi);
        }
        if (r != VK_SUCCESS) {
            pthread_mutex_lock(&d->queue_lock);
            q->cache_busy = false;
            pthread_mutex_unlock(&d->queue_lock);
            free(c); free(e);
            return bc_fail_vk(r, "reset cached cb");
        }
    } else {
        if (bc_alloc_oneshot_cmd(d, &c->cmd) != 0) {
            free(c); free(e);
            return -1;
        }
        VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        VkResult r = d->CreateFence(d->dev, &fci, NULL, &c->fence);
        if (r != VK_SUCCESS) {
            bc_free_cmd(d, c->cmd);
            free(c); free(e);
            return bc_fail_vk(r, "vkCreateFence");
        }
    }

    uint64_t seq = 0;
    pthread_mutex_lock(&d->queue_lock);
    seq = ++q->cb_seq;
    pthread_mutex_unlock(&d->queue_lock);

    const char *want_prof = getenv("LLAMA_BLOOD_VK_PROFILE");
    const char *want_ts = getenv("LLAMA_BLOOD_VK_TIMESTAMPS");
    if (want_prof && strcmp(want_prof, "1") == 0 && seq == 5 && d->timestamp_period > 0.0f && d->timestamp_valid_bits > 0) {
        VkQueryPoolCreateInfo qpci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = BC_PROF_MAX * 2,
        };
        if (d->CreateQueryPool(d->dev, &qpci, NULL, &c->qpool) == VK_SUCCESS) {
            c->prof_entries = calloc(BC_PROF_MAX, sizeof(bc_prof_entry));
            if (c->prof_entries) {
                d->CmdResetQueryPool(c->cmd, c->qpool, 0, BC_PROF_MAX * 2);
                c->prof_active = true;
            }
        }
    } else if (want_ts && strcmp(want_ts, "1") == 0 && d->timestamp_period > 0.0f && d->timestamp_valid_bits > 0) {
        VkQueryPoolCreateInfo qpci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 2,
        };
        if (d->CreateQueryPool(d->dev, &qpci, NULL, &c->qpool) == VK_SUCCESS) {
            d->CmdResetQueryPool(c->cmd, c->qpool, 0, 2);
            d->CmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->qpool, 0);
            c->has_timestamps = true;
        }
    }

    *out_cb = bc_handle(c);
    *out_enc = bc_handle(e);
    return 0;
}

int32_t bc_enc_pipeline(uint64_t enc, uint64_t pipe) {
    bc_enc *e = bc_get(enc, BC_ENC);
    bc_pipe *p = bc_get(pipe, BC_PIPE);
    if (!e || !p) return bc_fail("bad pipeline binding");
    e->pipe = p;
    memset(&e->pc, 0, sizeof e->pc);
    e->bound_bufs = 0;
    e->bound_words = 0;
    return 0;
}

int32_t bc_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off) {
    bc_enc *e = bc_get(enc, BC_ENC);
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!e || !b || off >= b->len || index >= BC_SLOTS) return bc_fail("bad buffer binding");
    e->pc.ptr[index] = b->bda + off;
    e->bound_bufs |= (1u << index);
    return 0;
}

int32_t bc_enc_u32s(uint64_t enc, uint32_t index, const uint32_t *src, size_t n) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e || !e->pipe || n == 0 || index >= BC_SLOTS) return bc_fail("bad params binding");
    if (index == e->pipe->primary_u_slot) {
        if (n > 8) return bc_fail("too many primary parameter words");
        memcpy(&e->pc.u[0], src, n * 4);
    } else if (index == e->pipe->secondary_u_slot) {
        if (n > 2) return bc_fail("too many secondary parameter words");
        memcpy(&e->pc.u[8], src, n * 4);
    } else {
        return bc_fail("unexpected params slot for kernel");
    }
    e->bound_words |= (1u << index);
    return 0;
}

int32_t bc_enc_threadgroup_mem(uint64_t enc, uint32_t index, uint64_t bytes) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e || index != 0 || (bytes % 16) != 0) return bc_fail("bad threadgroup memory binding");
    return 0;
}

int32_t bc_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e || !e->pipe) return bc_fail("dispatch without a pipeline");
    bc_pipe *p = e->pipe;
    bc_dev *d = e->cb->queue->dev;
    if (!gx || !gy || !gz || !tx || !ty || !tz) return bc_fail("empty dispatch");
    if (p->req_tx && (tx != p->req_tx || ty != p->req_ty || tz != p->req_tz)) {
        char msg[112];
        snprintf(msg, sizeof msg, "bad block size (%u,%u,%u), kernel requires (%u,%u,%u)", tx, ty, tz, p->req_tx, p->req_ty, p->req_tz);
        return bc_fail(msg);
    }
    if ((e->bound_words & p->words_mask) != p->words_mask) {
        return bc_fail("missing required parameter binding");
    }
    d->CmdBindPipeline(e->cb->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    d->CmdPushConstants(e->cb->cmd, d->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bc_vk_pc), &e->pc);
    if (e->cb->prof_active && e->cb->prof_count < BC_PROF_MAX) {
        uint32_t idx = e->cb->prof_count++;
        e->cb->prof_entries[idx] = (bc_prof_entry){ .name = p->name, .gx = gx };
        d->CmdWriteTimestamp(e->cb->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, e->cb->qpool, idx * 2);
        d->CmdDispatch(e->cb->cmd, gx, gy, gz);
        d->CmdWriteTimestamp(e->cb->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, e->cb->qpool, idx * 2 + 1);
    } else {
        d->CmdDispatch(e->cb->cmd, gx, gy, gz);
    }
    return 0;
}

int32_t bc_enc_barrier(uint64_t enc) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e) return bc_fail("not an encoder");
    bc_dev *d = e->cb->queue->dev;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    d->CmdPipelineBarrier(e->cb->cmd,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &mb, 0, NULL, 0, NULL);
    return 0;
}

int32_t bc_cb_commit(uint64_t cb, uint64_t enc) {
    bc_cb *c = bc_get(cb, BC_CB);
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!c || !e) return bc_fail("commit without a command buffer");
    free(e);
    bc_dev *d = c->queue->dev;

    // Ensure host sees all shader writes after fence wait.
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
    };
    d->CmdPipelineBarrier(c->cmd,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &mb, 0, NULL, 0, NULL);
    if (c->has_timestamps) {
        d->CmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->qpool, 1);
    }
    VK_TRY(d->EndCommandBuffer(c->cmd), "vkEndCommandBuffer");

    c->submit_ns = bc_now_ns();
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &c->cmd,
    };
    pthread_mutex_lock(&d->queue_lock);
    VkResult r = d->QueueSubmit(d->queue, 1, &si, c->fence);
    pthread_mutex_unlock(&d->queue_lock);
    if (r != VK_SUCCESS) return bc_fail_vk(r, "vkQueueSubmit");
    c->submitted = true;
    return 0;
}

int32_t bc_cb_wait(uint64_t cb, uint64_t *t0, uint64_t *t1) {
    bc_cb *c = bc_get(cb, BC_CB);
    if (!c) return bc_fail("wait without a command buffer");
    bc_dev *d = c->queue->dev;
    VkResult r = d->WaitForFences(d->dev, 1, &c->fence, VK_TRUE, UINT64_MAX);
    uint64_t done_ns = bc_now_ns();
    uint64_t start_ns = c->submit_ns;
    uint64_t end_ns = done_ns >= start_ns ? done_ns : start_ns;
    if (r == VK_SUCCESS && c->prof_active && c->prof_count > 0) {
        uint32_t nq = c->prof_count * 2;
        uint64_t *ts = calloc(nq, sizeof(uint64_t));
        if (ts && d->GetQueryPoolResults(d->dev, c->qpool, 0, nq, nq * sizeof(uint64_t), ts,
                                         sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            struct { const char *name; uint32_t calls; double ms; double max_ms; uint32_t max_gx; } agg[32];
            int n_agg = 0;
            double sum_ms = 0.0;
            for (uint32_t i = 0; i < c->prof_count; i++) {
                uint64_t t_a = ts[i * 2], t_b = ts[i * 2 + 1];
                double ms = (t_b >= t_a) ? ((double)(t_b - t_a) * (double)d->timestamp_period / 1e6) : 0.0;
                sum_ms += ms;
                int f = -1;
                for (int j = 0; j < n_agg; j++) {
                    if (strcmp(agg[j].name, c->prof_entries[i].name) == 0) { f = j; break; }
                }
                if (f < 0 && n_agg < 32) {
                    f = n_agg++;
                    agg[f].name = c->prof_entries[i].name;
                    agg[f].calls = 0; agg[f].ms = 0.0; agg[f].max_ms = 0.0; agg[f].max_gx = 0;
                }
                if (f >= 0) {
                    agg[f].calls++;
                    agg[f].ms += ms;
                    if (ms > agg[f].max_ms) { agg[f].max_ms = ms; agg[f].max_gx = c->prof_entries[i].gx; }
                }
            }
            double span_ms = (ts[nq - 1] >= ts[0]) ? ((double)(ts[nq - 1] - ts[0]) * (double)d->timestamp_period / 1e6) : 0.0;
            fprintf(stderr, "llama-blood-vk profile (cb#5, dispatches=%u, wall=%.2f ms, gpu_span=%.2f ms, sum=%.2f ms):\n",
                    c->prof_count, (double)(end_ns - start_ns) / 1e6, span_ms, sum_ms);
            for (int j = 0; j < n_agg; j++) {
                fprintf(stderr, "  %-24s calls=%3u total=%6.2f ms max=%5.2f ms (gx=%u)\n",
                        agg[j].name, agg[j].calls, agg[j].ms, agg[j].max_ms, agg[j].max_gx);
            }
        }
        free(ts);
    } else if (r == VK_SUCCESS && c->has_timestamps) {
        uint64_t ts[2] = {0, 0};
        if (d->GetQueryPoolResults(d->dev, c->qpool, 0, 2, sizeof ts, ts, sizeof(uint64_t),
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
            ts[1] >= ts[0]) {
            uint64_t span_ns = (uint64_t)((double)(ts[1] - ts[0]) * (double)d->timestamp_period);
            end_ns = start_ns + span_ns;
        }
    }
    bc_release(cb);
    if (r != VK_SUCCESS) return bc_fail_vk(r, "vkWaitForFences");
    *t0 = start_ns;
    *t1 = end_ns;
    return 0;
}

void bc_release(uint64_t h) {
    if (!h) return;
    void *p = (void *)(uintptr_t)h;
    switch (*(uint32_t *)p) {
        case BC_DEV:
            bc_dev_unref(p);
            return;
        case BC_QUEUE: {
            bc_queue *q = p;
            bc_dev *d = q->dev;
            if (q->cached_fence) d->DestroyFence(d->dev, q->cached_fence, NULL);
            if (q->cached_cmd) bc_free_cmd(d, q->cached_cmd);
            bc_dev_unref(d);
            break;
        }
        case BC_BUF: {
            bc_buf *b = p;
            bc_dev *d = b->dev;
            if (b->mapped) d->UnmapMemory(d->dev, b->mem);
            if (b->buf) d->DestroyBuffer(d->dev, b->buf, NULL);
            if (b->mem) d->FreeMemory(d->dev, b->mem, NULL);
            if (b->file_map) {
                if (b->is_malloc_host) free(b->file_map);
                else munmap(b->file_map, b->file_map_len);
            }
            atomic_fetch_sub(&d->allocated, b->is_imported_host ? b->file_map_len : b->len);
            bc_dev_unref(d);
            break;
        }
        case BC_LIB:
            bc_lib_unref(p);
            return;
        case BC_PIPE: {
            bc_pipe *pp = p;
            if (pp->pipe) pp->lib->dev->DestroyPipeline(pp->lib->dev->dev, pp->pipe, NULL);
            bc_lib_unref(pp->lib);
            break;
        }
        case BC_CB: {
            bc_cb *c = p;
            bc_queue *q = c->queue;
            bc_dev *d = q->dev;
            if (c->qpool) d->DestroyQueryPool(d->dev, c->qpool, NULL);
            free(c->prof_entries);
            bool parked = false;
            if (c->cmd && c->fence) {
                pthread_mutex_lock(&d->queue_lock);
                if (c->from_pool) {
                    q->cache_busy = false;
                    parked = true;
                } else if (!q->cached_cmd && !q->cached_fence) {
                    q->cached_cmd = c->cmd;
                    q->cached_fence = c->fence;
                    q->cache_busy = false;
                    parked = true;
                }
                pthread_mutex_unlock(&d->queue_lock);
            }
            if (!parked) {
                if (c->fence) d->DestroyFence(d->dev, c->fence, NULL);
                if (c->cmd) bc_free_cmd(d, c->cmd);
            }
            break;
        }
        default:
            break;
    }
    free(p);
}
