#if defined(IMU_CNN_ST) && defined(IMU_CNN_SELFTEST_HEADER_PATH)
#include <string.h>
#include "nn/imu_cnn.h"
#include "classify/cyccnt.h"
/* generated locally by tools/imu_cnn_selftest_gen.py: CNN_ST_N raw windows (g, deg/s) with labels and the
 * classes that the float and the int8 ONNX models give on the host */
#include IMU_CNN_SELFTEST_HEADER_PATH

#define SELFTEST_MAGIC 0xC11A5E1Fu

typedef struct {
    uint32_t magic;
    uint32_t state;         /* 0 not run, 1 done */
    uint32_t n;             /* windows run */
    uint32_t init_err;      /* imu_cnn_init() result, 0 = ok */
    uint32_t run_err;       /* windows where the network returned an error */
    uint32_t agree_int8;    /* class == class of the host int8 ONNX model */
    uint32_t agree_float;   /* class == class of the host float ONNX model */
    uint32_t agree_label;   /* class == label (these windows were all used for training: not an accuracy) */
    uint32_t prep_cyc_max;
    uint32_t run_cyc_min;
    uint32_t run_cyc_max;
    int32_t  pred[CNN_ST_N];
} cnn_selftest_t;

volatile cnn_selftest_t g_cnn_selftest;

static imu_window_t s_win;

void imu_cnn_selftest(void)
{
    volatile cnn_selftest_t *r = &g_cnn_selftest;
    r->magic = SELFTEST_MAGIC;
    r->state = 0;
    r->n = CNN_ST_N;
    r->run_cyc_min = 0xFFFFFFFFu;
    r->init_err = (uint32_t)imu_cnn_init();
    if (r->init_err) { r->state = 1; return; }
    for (uint32_t k = 0; k < CNN_ST_N; k++) {
        memset(&s_win, 0, sizeof s_win);
        memcpy(s_win.buf, cnn_st_raw[k], sizeof s_win.buf);   /* head 0: sample 0 is the oldest */
        s_win.clean = IMU_WIN_SIZE;
        uint32_t cp = 0, cr = 0;
        int cls = imu_cnn_classify(&s_win, &cp, &cr);
        r->pred[k] = cls;
        if (cls < 0) { r->run_err++; continue; }
        if ((uint32_t)cls == cnn_st_exp_int8[k]) r->agree_int8++;
        if ((uint32_t)cls == cnn_st_exp_float[k]) r->agree_float++;
        if ((uint32_t)cls == cnn_st_label[k]) r->agree_label++;
        if (cp > r->prep_cyc_max) r->prep_cyc_max = cp;
        if (cr > r->run_cyc_max) r->run_cyc_max = cr;
        if (cr < r->run_cyc_min) r->run_cyc_min = cr;
    }
    r->state = 1;
}
#endif
