#ifndef HW_COMMON_H
#define HW_COMMON_H

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define HW_MAGIC_IN  0x46315748u /* "HW1F" */
#define HW_MAGIC_OUT 0x4F315748u /* "HW1O" */
#define HW_VERSION   1u

#define HW_MODE_ANALYTIC 1u
#define HW_MODE_TREE     2u
#define HW_MODE_COMBINED 3u
#define HW_MODE_PROBE    99u

#define HW_MAX_FILE_BYTES (64u * 1024u * 1024u)
#define HW_MAX_COUPONS    64u
#define HW_MAX_STEPS      1024u
#define HW_MAX_JMAX       2048u
#define HW_MAX_REPS       10000u

/* Exact shared exit codes */
#define HW_OK             0
#define HW_ERR_ARGC       2
#define HW_ERR_OPEN_IN    3
#define HW_ERR_READ_IN    4
#define HW_ERR_HEADER     5
#define HW_ERR_DOMAIN_A   6
#define HW_ERR_DOMAIN_SIG 7
#define HW_ERR_DOMAIN_DF  8
#define HW_ERR_TREE_DOM   9
#define HW_ERR_NONFIN_IN  10
#define HW_ERR_MMAP       11
#define HW_ERR_ALIAS      12
#define HW_ERR_OUTPUT_IO  13
#define HW_ERR_NONFIN_OUT 14
#define HW_ERR_CONVERGENCE 15

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t mode;
    uint32_t flags;
    uint32_t n_analytic;
    uint32_t n_trees;
    uint32_t max_coupons;
    uint32_t max_steps;
    uint32_t reps;
    uint32_t reserved0;
    uint64_t payload_bytes;
    uint64_t reserved1;
    uint64_t reserved2;
} HWInputHeader;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t mode;
    uint32_t n_analytic;
    uint32_t n_trees;
    uint32_t reps;
    uint64_t elapsed_ticks;
    uint64_t cntfrq_hz;
    uint64_t payload_bytes;
    uint64_t reserved1;
    uint64_t reserved2;
} HWOutputHeader;

typedef struct {
    double price;
    double r_star;
    double pv_underlying;
    double zcb_fit_err;
} HWAnalyticOut;

typedef struct {
    double price;
    double swap_pv0;
    double max_zcb_err;
    double min_prob;
    double j_max_f64;
    double alpha_0;
    double ex_count_f64;
    double r_star_first;
    double ex_boundary[16];
} HWTreeOut;

static inline uint64_t hw_read_cntvct(void) {
    uint64_t val;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(val) :: "memory");
    return val;
}

static inline uint64_t hw_read_cntfrq(void) {
    uint64_t val;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(val));
    return val;
}

static inline int hw_is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7FFull) != 0x7FFull;
}

static inline size_t hw_analytic_task_stride(uint32_t max_coupons) {
    return 64u + 24u * (size_t)max_coupons;
}

static inline size_t hw_tree_dbl_stride(uint32_t max_steps) {
    size_t n_s = (size_t)max_steps + 1u;
    return (n_s + 1u) & ~((size_t)1u);
}

static inline size_t hw_tree_mask_bytes(uint32_t max_steps) {
    size_t n_s = (size_t)max_steps + 1u;
    return (n_s + 15u) & ~((size_t)15u);
}

static inline size_t hw_tree_task_stride(uint32_t max_steps) {
    return 64u + 16u * hw_tree_dbl_stride(max_steps) + hw_tree_mask_bytes(max_steps);
}

static inline int hw_check_f64_array_finite(const double *arr, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!hw_is_finite_f64(arr[i])) {
            return 0;
        }
    }
    return 1;
}

/* Matched 4 KiB page-stride pre-touch (identical across ARM64, Scalar-C, NEON-C) */
static inline void hw_pretouch_pages(uint8_t *buf, size_t bytes) {
    volatile uint64_t *p = (volatile uint64_t *)buf;
    for (size_t off = 0; off < bytes; off += 4096u) {
        p[off / sizeof(uint64_t)] = 0ull;
    }
}

/* 20-point Gauss-Hermite positive nodes & normalized weights for N(0, 1) */
static const double HW_GH20_Z[10] = {
    0.34696415708135597,
    1.0429453488027509,
    1.7452473208141268,
    2.4586636111723679,
    3.1890148165533896,
    3.9439673506573163,
    4.7345813340460552,
    5.5787388058932015,
    6.5105901570136542,
    7.6190485416797582,
};

static const double HW_GH20_W[10] = {
    0.26079306344955477,
    0.16173933398400003,
    0.061506372063976959,
    0.013997837447100996,
    0.0018301031310804924,
    0.00012882627996192942,
    4.4021210902308646e-06,
    6.127490259982928e-08,
    2.4820623623151797e-10,
    1.2578006724379264e-13,
};

static inline int hw_read_all(int fd, uint8_t *buf, size_t len) {
    size_t done = 0;
    while (done < len) {
        ssize_t r = read(fd, buf + done, len - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static inline int hw_write_all(int fd, const uint8_t *buf, size_t len) {
    size_t done = 0;
    while (done < len) {
        ssize_t w = write(fd, buf + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

static inline int hw_validate_header(const HWInputHeader *hdr, size_t file_size, uint64_t *out_payload_bytes) {
    if (hdr->magic != HW_MAGIC_IN || hdr->version != HW_VERSION) return HW_ERR_HEADER;
    if (hdr->reps < 1u || hdr->reps > HW_MAX_REPS) return HW_ERR_HEADER;
    if (hdr->reserved0 != 0u || hdr->reserved1 != 0ull || hdr->reserved2 != 0ull) return HW_ERR_HEADER;

    uint64_t expected_in = 0;
    uint64_t expected_out = 0;

    if (hdr->mode == HW_MODE_PROBE) {
        if (hdr->flags > 3u || hdr->n_analytic < 1u || hdr->n_analytic > 65536u || hdr->n_trees != 0u) {
            return HW_ERR_HEADER;
        }
        expected_in = (uint64_t)hdr->n_analytic * sizeof(double);
        expected_out = expected_in;
    } else if (hdr->mode == HW_MODE_ANALYTIC) {
        if (hdr->flags != 0u || hdr->n_analytic < 1u || hdr->n_trees != 0u) return HW_ERR_HEADER;
        if (hdr->max_coupons < 2u || hdr->max_coupons > HW_MAX_COUPONS || (hdr->max_coupons & 1u)) {
            return HW_ERR_HEADER;
        }
        expected_in = (uint64_t)hdr->n_analytic * hw_analytic_task_stride(hdr->max_coupons);
        expected_out = (uint64_t)hdr->n_analytic * sizeof(HWAnalyticOut);
    } else if (hdr->mode == HW_MODE_TREE) {
        if (hdr->flags != 0u || hdr->n_analytic != 0u || hdr->n_trees < 1u) return HW_ERR_HEADER;
        if (hdr->max_steps < 2u || hdr->max_steps > HW_MAX_STEPS) return HW_ERR_HEADER;
        expected_in = (uint64_t)hdr->n_trees * hw_tree_task_stride(hdr->max_steps);
        expected_out = (uint64_t)hdr->n_trees * sizeof(HWTreeOut);
    } else if (hdr->mode == HW_MODE_COMBINED) {
        if (hdr->flags != 0u || hdr->n_analytic < 1u || hdr->n_trees < 1u) return HW_ERR_HEADER;
        if (hdr->max_coupons < 2u || hdr->max_coupons > HW_MAX_COUPONS || (hdr->max_coupons & 1u)) {
            return HW_ERR_HEADER;
        }
        if (hdr->max_steps < 2u || hdr->max_steps > HW_MAX_STEPS) return HW_ERR_HEADER;
        expected_in = (uint64_t)hdr->n_analytic * hw_analytic_task_stride(hdr->max_coupons)
                    + (uint64_t)hdr->n_trees * hw_tree_task_stride(hdr->max_steps);
        expected_out = (uint64_t)hdr->n_analytic * sizeof(HWAnalyticOut)
                     + (uint64_t)hdr->n_trees * sizeof(HWTreeOut);
    } else {
        return HW_ERR_HEADER;
    }

    if (hdr->payload_bytes != expected_in) return HW_ERR_HEADER;
    if (file_size != 64u + expected_in) return HW_ERR_HEADER;
    *out_payload_bytes = expected_out;
    return HW_OK;
}

#endif /* HW_COMMON_H */
