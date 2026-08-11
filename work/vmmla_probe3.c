#include <stdio.h>
#include <arm_neon.h>
int main(void) {
    int8_t A[16] = {0}, B[16] = {0};
    /* map: for each index i, A[i]=B[i]=1 -> which lane? */
    for (int i = 0; i < 16; i++) {
        int8_t a[16] = {0}, b[16] = {0};
        a[i] = 1; b[i] = 1;
        int32x4_t r = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(a), vld1q_s8(b));
        printf("idx %2d -> [%d %d %d %d]\n", i, r[0], r[1], r[2], r[3]);
    }
    /* also: A[i]=1, B[j]=1 for i!=j -> which lanes light? test a few */
    (void)A; (void)B;
    return 0;
}
