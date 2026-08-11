#include <stdio.h>
#include <arm_neon.h>
int main(void) {
    /* A as 4x4 row-major: rows [1..4],[5..8],[9..12],[13..16] */
    int8_t adata[16] = {1,2,3,4, 5,6,7,8, 9,10,11,12, 13,14,15,16};
    /* B as 4x4: identity */
    int8_t bdata[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    int8x16_t A = vld1q_s8(adata);
    int8x16_t B = vld1q_s8(bdata);
    int32x4_t r = vmmlaq_s32(vdupq_n_s32(0), A, B);
    printf("A x identity: [%d %d %d %d]\n", r[0], r[1], r[2], r[3]);
    /* B = all-ones: each output lane = sum of one row? one col? */
    int8_t bons[16] = {1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1};
    B = vld1q_s8(bons);
    r = vmmlaq_s32(vdupq_n_s32(0), A, B);
    printf("A x ones:    [%d %d %d %d]  (rows sums = 10,26,42,58; col sums = 28,32,36,40)\n", r[0], r[1], r[2], r[3]);
    return 0;
}
