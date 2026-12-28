// Multi-node Blood GPU pipeline fabric: low-latency TCP transport (TCP_NODELAY + TCP_QUICKACK),
// IEEE-754 f32 <-> f16 activation wire compression, and lightweight background /health responder
// for Kubernetes worker readiness probes without interrupting persistent coordinator streams.

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>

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
        int cfd = accept4(lfd, NULL, NULL, SOCK_CLOEXEC);
        if (cfd < 0) {
            if (errno == EINTR) continue;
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
        ssize_t n = recv(fd, buf + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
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
        int cfd = accept4(lfd, NULL, NULL, SOCK_CLOEXEC);
        if (cfd < 0) {
            if (errno == EINTR) continue;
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
