#include <stdio.h>
#include <arm_neon.h>
static void show(const char *tag, int8_t *A, int8_t *B) {
    int32x4_t r = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(A), vld1q_s8(B));
    printf("%s: [%d %d %d %d]\n", tag, r[0], r[1], r[2], r[3]);
}
int main(void) {
    int8_t z[16] = {0};
    int8_t a0[16] = {1,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0};
    int8_t a1[16] = {0,1,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0};
    int8_t a4[16] = {0,0,0,0, 1,0,0,0, 0,0,0,0, 0,0,0,0};
    int8_t a5[16] = {0,0,0,0, 0,1,0,0, 0,0,0,0, 0,0,0,0};
    int8_t b0[16] = {1,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0};
    int8_t b1[16] = {0,1,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0};
    int8_t b4[16] = {0,0,0,0, 1,0,0,0, 0,0,0,0, 0,0,0,0};
    int8_t b5[16] = {0,0,0,0, 0,1,0,0, 0,0,0,0, 0,0,0,0};
    show("A0xB0", a0, b0);
    show("A0xB1", a0, b1);
    show("A0xB4", a0, b4);
    show("A0xB5", a0, b5);
    show("A1xB0", a1, b0);
    show("A4xB0", a4, b0);
    show("A5xB0", a5, b0);
    show("A4xB4", a4, b4);
    show("A4xB5", a4, b5);
    show("A5xB5", a5, b5);
    (void)z;
    return 0;
}
