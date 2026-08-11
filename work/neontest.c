#include <arm_neon.h>
#if defined(__ARM_FEATURE_DOTPROD)
int main(){ int8x16_t a=vdupq_n_s8(1), b=vdupq_n_s8(2); int32x4_t c=vdotq_s32(vdupq_n_s32(0),a,b); return vaddvq_s32(c); }
#else
#error "no dotprod"
#endif
