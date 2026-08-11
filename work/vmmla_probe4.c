#include <stdio.h>
#include <arm_neon.h>
int main(void) {
    /* A[i]=1, B[j]=1 for all (i,j) pairs -> which lane lights? */
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++) {
            int8_t a[16] = {0}, b[16] = {0};
            a[i] = 1; b[j] = 1;
            int32x4_t r = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(a), vld1q_s8(b));
            if (r[0] || r[1] || r[2] || r[3])
                printf("A[%2d] x B[%2d] -> [%d %d %d %d]\n", i, j, r[0], r[1], r[2], r[3]);
        }
    }
    return 0;
}
