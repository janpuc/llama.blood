// Multi-node Blood GPU pipeline fabric: low-latency TCP transport (TCP_NODELAY + TCP_QUICKACK),
// IEEE-754 f32 <-> f16 activation wire compression, and lightweight background /health responder
// for Kubernetes worker readiness probes without interrupting persistent coordinator streams.

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>

static volatile sig_atomic_t g_bc_stop_requested = 0;

static void bc_handle_stop_signal(int sig) {
    (void)sig;
    g_bc_stop_requested = 1;
}

void bc_install_stop_signals(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = bc_handle_stop_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // Do not set SA_RESTART so blocking syscalls wake on SIGTERM/SIGINT.
    (void)sigaction(SIGINT, &sa, NULL);
    (void)sigaction(SIGTERM, &sa, NULL);
}

int32_t bc_stop_requested(void) {
    return g_bc_stop_requested ? 1 : 0;
}

static void bc_tune_tcp(int fd) {
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    (void)setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof one);
#ifdef TCP_QUICKACK
    (void)setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof one);
#endif
    int buf_sz = 4 * 1024 * 1024;
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof buf_sz);
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof buf_sz);
}

int32_t bc_net_listen(const uint8_t *host, size_t host_len, uint32_t port, uint64_t *out_fd) {
    char hbuf[256];
    if (host_len >= sizeof hbuf) return bc_fail("listen host too long");
    memcpy(hbuf, host, host_len);
    hbuf[host_len] = 0;

    char pbuf[16];
    snprintf(pbuf, sizeof pbuf, "%u", port);

    struct addrinfo hints;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    struct addrinfo *res = NULL;
    int gai = getaddrinfo(host_len > 0 ? hbuf : "0.0.0.0", pbuf, &hints, &res);
    if (gai != 0 || !res) {
        char msg[256];
        snprintf(msg, sizeof msg, "getaddrinfo(%s:%u): %s", hbuf, port, gai_strerror(gai));
        return bc_fail(msg);
    }

    int fd = socket(res->ai_family, res->ai_socktype | SOCK_CLOEXEC, res->ai_protocol);
    if (fd < 0) {
        int e = errno;
        freeaddrinfo(res);
        return bc_fail(strerror(e));
    }
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (bind(fd, res->ai_addr, res->ai_addrlen) != 0) {
        int e = errno;
        close(fd);
        freeaddrinfo(res);
        return bc_fail(strerror(e));
    }
    freeaddrinfo(res);
    if (listen(fd, 16) != 0) {
        int e = errno;
        close(fd);
        return bc_fail(strerror(e));
    }
    *out_fd = (uint64_t)(uint32_t)fd;
    return 0;
}

int32_t bc_net_accept(uint64_t listen_fd, uint64_t *out_fd) {
    int lfd = (int)(uint32_t)listen_fd;
    for (;;) {
        if (g_bc_stop_requested) return bc_fail("shutdown requested");
        struct pollfd pfd = { .fd = lfd, .events = POLLIN };
        int pr = poll(&pfd, 1, 250);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return bc_fail(strerror(errno));
        }
        int cfd = accept4(lfd, NULL, NULL, SOCK_CLOEXEC);
        if (cfd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return bc_fail(strerror(errno));
        }
        bc_tune_tcp(cfd);
        *out_fd = (uint64_t)(uint32_t)cfd;
        return 0;
    }
}

int32_t bc_net_connect(const uint8_t *host, size_t host_len, uint32_t port, uint32_t timeout_ms, uint64_t *out_fd) {
    char hbuf[256];
    if (host_len == 0 || host_len >= sizeof hbuf) return bc_fail("invalid peer host");
    memcpy(hbuf, host, host_len);
    hbuf[host_len] = 0;

    char pbuf[16];
    snprintf(pbuf, sizeof pbuf, "%u", port);

    struct addrinfo hints;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    struct addrinfo *res = NULL;
    int gai = getaddrinfo(hbuf, pbuf, &hints, &res);
    if (gai != 0 || !res) {
        char msg[256];
        snprintf(msg, sizeof msg, "resolve %s:%u: %s", hbuf, port, gai_strerror(gai));
        return bc_fail(msg);
    }

    int last_err = ECONNREFUSED;
    for (struct addrinfo *ai = res; ai != NULL; ai = ai->ai_next) {
        int fd = socket(ai->ai_family, ai->ai_socktype | SOCK_CLOEXEC | SOCK_NONBLOCK, ai->ai_protocol);
        if (fd < 0) { last_err = errno; continue; }
        int rc = connect(fd, ai->ai_addr, ai->ai_addrlen);
        if (rc != 0 && errno != EINPROGRESS) {
            last_err = errno;
            close(fd);
            continue;
        }
        if (rc != 0) {
            struct pollfd pfd = { .fd = fd, .events = POLLOUT };
            int pr = poll(&pfd, 1, (int)(timeout_ms ? timeout_ms : 5000u));
            if (pr <= 0) {
                last_err = pr == 0 ? ETIMEDOUT : errno;
                close(fd);
                continue;
            }
            int so_err = 0;
            socklen_t slen = sizeof so_err;
            if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) != 0 || so_err != 0) {
                last_err = so_err ? so_err : errno;
                close(fd);
                continue;
            }
        }
        int flags = fcntl(fd, F_GETFL, 0);
        if (flags >= 0) (void)fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
        bc_tune_tcp(fd);
        freeaddrinfo(res);
        *out_fd = (uint64_t)(uint32_t)fd;
        return 0;
    }
    freeaddrinfo(res);
    char msg[256];
    snprintf(msg, sizeof msg, "connect %s:%u: %s", hbuf, port, strerror(last_err));
    return bc_fail(msg);
}

int32_t bc_net_send_all(uint64_t fd_h, const uint8_t *buf, size_t len) {
    int fd = (int)(uint32_t)fd_h;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return bc_fail(strerror(errno));
        }
        if (n == 0) return bc_fail("peer closed connection during send");
        sent += (size_t)n;
    }
    return 0;
}

int32_t bc_net_recv_all(uint64_t fd_h, uint8_t *buf, size_t len) {
    int fd = (int)(uint32_t)fd_h;
    size_t got = 0;
    while (got < len) {
        if (g_bc_stop_requested) return bc_fail("shutdown requested");
        struct pollfd pfd = { .fd = fd, .events = POLLIN };
        int pr = poll(&pfd, 1, 250);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return bc_fail(strerror(errno));
        }
        ssize_t n = recv(fd, buf + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return bc_fail(strerror(errno));
        }
        if (n == 0) return bc_fail("peer closed connection");
        got += (size_t)n;
    }
#ifdef TCP_QUICKACK
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof one);
#endif
    return 0;
}

void bc_net_close(uint64_t fd_h) {
    int fd = (int)(uint32_t)fd_h;
    if (fd >= 0) close(fd);
}

void bc_sleep_ms(uint32_t ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000u;
    ts.tv_nsec = (long)(ms % 1000u) * 1000000L;
    nanosleep(&ts, NULL);
}

// IEEE-754 binary32 <-> binary16 conversion (round-to-nearest-even) for 2x wire compression.
static inline uint16_t bc_f32_bits_to_f16(uint32_t f) {
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = (mant >> shift) + ((mant >> (shift - 1)) & 1u);
        return (uint16_t)(sign | half);
    }
    if (exp >= 31) {
        if ((f & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t round_bit = (mant + 0x0FFFu + ((mant >> 13) & 1u)) >> 13;
    return (uint16_t)(sign | (((uint32_t)exp << 10) + round_bit));
}

static inline uint32_t bc_f16_to_f32_bits(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return sign;
        exp = 1;
        while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
        mant &= 0x03FFu;
        return sign | ((exp + 112u) << 23) | (mant << 13);
    }
    if (exp == 31) {
        return sign | 0x7F800000u | (mant << 13);
    }
    return sign | ((exp + 112u) << 23) | (mant << 13);
}

int32_t bc_f32_to_f16(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_len) {
    size_t n = src_len / 4;
    if (src_len != n * 4 || dst_len < n * 2) return bc_fail("bc_f32_to_f16 buffer size mismatch");
    for (size_t i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, src + i * 4, 4);
        uint16_t h = bc_f32_bits_to_f16(bits);
        memcpy(dst + i * 2, &h, 2);
    }
    return 0;
}

int32_t bc_f16_to_f32(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_len) {
    size_t n = src_len / 2;
    if (src_len != n * 2 || dst_len < n * 4) return bc_fail("bc_f16_to_f32 buffer size mismatch");
    for (size_t i = 0; i < n; i++) {
        uint16_t h;
        memcpy(&h, src + i * 2, 2);
        uint32_t bits = bc_f16_to_f32_bits(h);
        memcpy(dst + i * 4, &bits, 4);
    }
    return 0;
}

// Lightweight background HTTP /health thread for Kubernetes worker liveness/readiness probes.
static void *bc_health_thread(void *arg) {
    int lfd = (int)(intptr_t)arg;
    static const char resp[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: 15\r\n"
        "Connection: close\r\n\r\n"
        "{\"status\":\"ok\"}";
    char reqbuf[512];
    for (;;) {
        if (g_bc_stop_requested) break;
        struct pollfd pfd = { .fd = lfd, .events = POLLIN };
        int pr = poll(&pfd, 1, 250);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int cfd = accept4(lfd, NULL, NULL, SOCK_CLOEXEC);
        if (cfd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            break;
        }
        (void)recv(cfd, reqbuf, sizeof reqbuf, 0);
        (void)send(cfd, resp, sizeof(resp) - 1, MSG_NOSIGNAL);
        close(cfd);
    }
    close(lfd);
    return NULL;
}

int32_t bc_health_start(uint32_t port) {
    if (port == 0) return 0;
    uint64_t lfd = 0;
    const uint8_t any[7] = "0.0.0.0";
    if (bc_net_listen(any, 7, port, &lfd) != 0) return -1;
    pthread_t th;
    if (pthread_create(&th, NULL, bc_health_thread, (void *)(intptr_t)(int)(uint32_t)lfd) != 0) {
        close((int)(uint32_t)lfd);
        return bc_fail("failed to start worker health thread");
    }
    pthread_detach(th);
    return 0;
}

// Lightweight background HTTP shard file server for single-download LAN distribution.
// Serves *.gguf and *.size files from a configured directory using chunked pread +
// POSIX_FADV_DONTNEED so serving multi-GiB shards keeps RAM and page-cache usage flat.
typedef struct {
    int lfd;
    char dir[1024];
} bc_shard_srv_arg;

typedef struct {
    int cfd;
    char dir[1024];
} bc_shard_conn_arg;

static bool bc_valid_shard_name(const char *name) {
    size_t n = strlen(name);
    if (n < 6 || n > 200) return false;
    bool ok_ext = (n > 5 && strcmp(name + n - 5, ".gguf") == 0) ||
                  (n > 5 && strcmp(name + n - 5, ".size") == 0);
    if (!ok_ext) return false;
    for (size_t i = 0; i < n; i++) {
        char c = name[i];
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        if (!ok) return false;
        if (c == '.' && i + 1 < n && name[i + 1] == '.') return false;
    }
    return true;
}

static int bc_send_raw_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static void *bc_shard_conn_thread(void *raw) {
    bc_shard_conn_arg *arg = (bc_shard_conn_arg *)raw;
    int cfd = arg->cfd;
    char dir[1024];
    memcpy(dir, arg->dir, sizeof dir);
    free(arg);

    char req[2048];
    ssize_t n = recv(cfd, req, sizeof(req) - 1, 0);
    if (n <= 0) { close(cfd); return NULL; }
    req[n] = '\0';

    char method[16] = {0}, path[512] = {0};
    if (sscanf(req, "%15s %511s", method, path) != 2) {
        const char *bad = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        (void)bc_send_raw_all(cfd, bad, strlen(bad));
        close(cfd);
        return NULL;
    }
    bool is_head = (strcmp(method, "HEAD") == 0);
    bool is_get = (strcmp(method, "GET") == 0);
    if (!is_get && !is_head) {
        const char *mna = "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        (void)bc_send_raw_all(cfd, mna, strlen(mna));
        close(cfd);
        return NULL;
    }

    const char *name = path;
    if (strncmp(name, "/shards/", 8) == 0) name += 8;
    else if (name[0] == '/') name += 1;

    if (!bc_valid_shard_name(name)) {
        const char *nf = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        (void)bc_send_raw_all(cfd, nf, strlen(nf));
        close(cfd);
        return NULL;
    }

    char full[1400];
    snprintf(full, sizeof full, "%s/%s", dir, name);
    int fd = open(full, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        const char *nf = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        (void)bc_send_raw_all(cfd, nf, strlen(nf));
        close(cfd);
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        const char *nf = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        (void)bc_send_raw_all(cfd, nf, strlen(nf));
        close(cfd);
        return NULL;
    }

    uint64_t fsize = (uint64_t)st.st_size;
    uint64_t start = 0;
    bool partial = false;
    const char *rng = strcasestr(req, "\r\nRange: bytes=");
    if (rng) {
        unsigned long long s = 0;
        if (sscanf(rng + 15, "%llu-", &s) == 1 && (uint64_t)s < fsize) {
            start = (uint64_t)s;
            partial = true;
        }
    }
    uint64_t rem = fsize - start;

    char hdr[512];
    int hlen = 0;
    if (partial) {
        hlen = snprintf(hdr, sizeof hdr,
            "HTTP/1.1 206 Partial Content\r\n"
            "Content-Type: application/octet-stream\r\n"
            "Accept-Ranges: bytes\r\n"
            "Content-Range: bytes %llu-%llu/%llu\r\n"
            "Content-Length: %llu\r\n"
            "Connection: close\r\n\r\n",
            (unsigned long long)start,
            (unsigned long long)(fsize - 1),
            (unsigned long long)fsize,
            (unsigned long long)rem);
    } else {
        hlen = snprintf(hdr, sizeof hdr,
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: application/octet-stream\r\n"
            "Accept-Ranges: bytes\r\n"
            "Content-Length: %llu\r\n"
            "Connection: close\r\n\r\n",
            (unsigned long long)fsize);
    }
    if (hlen <= 0 || bc_send_raw_all(cfd, hdr, (size_t)hlen) != 0 || is_head) {
        close(fd);
        close(cfd);
        return NULL;
    }

    const size_t chunk = 1024u * 1024u;
    uint8_t *buf = (uint8_t *)malloc(chunk);
    if (buf) {
        uint64_t off = start;
        while (rem > 0 && !g_bc_stop_requested) {
            size_t want = rem < (uint64_t)chunk ? (size_t)rem : chunk;
            ssize_t got = pread(fd, buf, want, (off_t)off);
            if (got < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (got == 0) break;
            if (bc_send_raw_all(cfd, buf, (size_t)got) != 0) break;
            (void)posix_fadvise(fd, (off_t)off, (off_t)got, POSIX_FADV_DONTNEED);
            off += (uint64_t)got;
            rem -= (uint64_t)got;
        }
        free(buf);
    }
    close(fd);
    close(cfd);
    return NULL;
}

static void *bc_shard_serve_thread(void *raw) {
    bc_shard_srv_arg *srv = (bc_shard_srv_arg *)raw;
    int lfd = srv->lfd;
    char dir[1024];
    memcpy(dir, srv->dir, sizeof dir);
    free(srv);

    for (;;) {
        if (g_bc_stop_requested) break;
        struct pollfd pfd = { .fd = lfd, .events = POLLIN };
        int pr = poll(&pfd, 1, 250);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int cfd = accept4(lfd, NULL, NULL, SOCK_CLOEXEC);
        if (cfd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            break;
        }
        bc_tune_tcp(cfd);
        bc_shard_conn_arg *carg = (bc_shard_conn_arg *)calloc(1, sizeof *carg);
        if (!carg) { close(cfd); continue; }
        carg->cfd = cfd;
        memcpy(carg->dir, dir, sizeof carg->dir);
        pthread_t th;
        if (pthread_create(&th, NULL, bc_shard_conn_thread, carg) == 0) {
            pthread_detach(th);
        } else {
            free(carg);
            close(cfd);
        }
    }
    close(lfd);
    return NULL;
}

int32_t bc_shard_serve_start(uint32_t port, const uint8_t *dir, size_t dir_len) {
    if (port == 0 || dir_len == 0 || dir_len >= 1024) return bc_fail("invalid shard server args");
    uint64_t lfd = 0;
    const uint8_t any[7] = "0.0.0.0";
    if (bc_net_listen(any, 7, port, &lfd) != 0) return -1;
    bc_shard_srv_arg *arg = (bc_shard_srv_arg *)calloc(1, sizeof *arg);
    if (!arg) {
        close((int)(uint32_t)lfd);
        return bc_fail("out of memory");
    }
    arg->lfd = (int)(uint32_t)lfd;
    memcpy(arg->dir, dir, dir_len);
    arg->dir[dir_len] = '\0';
    pthread_t th;
    if (pthread_create(&th, NULL, bc_shard_serve_thread, arg) != 0) {
        close(arg->lfd);
        free(arg);
        return bc_fail("failed to start shard server thread");
    }
    pthread_detach(th);
    fprintf(stderr, "llama-blood-server: serving shards from %s on http://0.0.0.0:%u/shards/\n",
            arg->dir, port);
    return 0;
}
