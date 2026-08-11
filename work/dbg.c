#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "qma.h"
#include "cl.h"
static unsigned short f2h(float f){ __fp16 h=(__fp16)f; unsigned short s; memcpy(&s,&h,2); return s;}
int main(int argc, char **argv) {
    qma_t m; char err[512];
    if (qma_load(&m, argv[1], 0, err, sizeof(err))) return 1;
    cl_engine_t e;
    if (cl_init(&e, &m)) return 1;
    const int M=64, N=16, T=2;
    const int nb=M/32;
    uint8_t *w=calloc((size_t)nb*N*18,1);
    srand(7);
    float *wref=malloc(sizeof(float)*(size_t)M*N);
    for (int n=0;n<N;n++) for (int b=0;b<nb;b++){
        uint8_t *blk=w+((size_t)n*nb+b)*18;
        unsigned short dh=f2h(0.05f*(b+1)); memcpy(blk,&dh,2);
        for (int k=0;k<32;k++){ int wv=(rand()%15)-7; blk[2 + (k & 15)] |= (uint8_t)(((wv + 8) & 0xF) << (4 * (k >> 4)));  /* LFM2.5 layout */ wref[(size_t)(b*32+k)*N+n]=0.05f*(b+1)*wv; }
    }
    float x[T*M], y[T*N];
    for (int i=0;i<T*M;i++) x[i]=(float)(rand()%2000-1000)/300.0f;
    cl_register_weight(&e,w,M,N);
    if (cl_matmul_q4(&e,w,M,N,T,x,y)) return 1;
    cl_weight_t *cw=NULL; for (int i=0;i<e.n_wtab;i++) if (e.wtab[i].w==w) cw=&e.wtab[i];
    int Tpad=(T+7)&~7;
    float emu0=0;
    for (int i=0;i<M;i+=4){
        unsigned us=cw->q[(size_t)(i>>2)*N+0];
        unsigned short sbits=cw->d[(size_t)(i>>5)*N+0];
        __fp16 sh; memcpy(&sh,&sbits,2); float sc=(float)sh;
        double ge = 0;
        for (int j=0;j<4;j++){
            int nib=(int)((us>>(4*j))&0xF);
            float xtv = x[0*M + (i+j)];
            emu0 += (float)(nib-8)*sc*xtv;
            ge += (double)wref[(size_t)(i+j)*N+0]*xtv;
        }
        {
            static double ecum = 0;
            for (int j=0;j<4;j++) ecum += (double)wref[(size_t)(i+j)*N+0]*x[0*M+i+j];
            if (i <= 40) printf("  i=%d emu_cum=%.4f exp_cum=%.4f\n", i, emu0, ecum);
        }
    }
    double exp00=0; for (int k=0;k<M;k++) exp00 += (double)wref[(size_t)k*N+0]*x[k];
    printf("emu0=%.5f  exp00=%.5f  gpu y[0][0]=%.5f\n", emu0, exp00, y[0]);
    printf("raw w[2..7]: %02x %02x %02x %02x %02x %02x\n", w[2],w[3],w[4],w[5],w[6],w[7]);
    printf("w[2]=%02x w[3]=%02x w[18]=%02x w[19]=%02x\n", w[2], w[3], w[18], w[19]);
    printf("w-by-q: %d %d %d %d %d %d %d %d\n", (cw->q[0]&0xF)-8, ((cw->q[0]>>4)&0xF)-8, ((cw->q[0]>>8)&0xF)-8, ((cw->q[0]>>12)&0xF)-8, (cw->q[16]&0xF)-8, ((cw->q[16]>>4)&0xF)-8, ((cw->q[16]>>8)&0xF)-8, ((cw->q[16]>>12)&0xF)-8);
    printf("w-by-wref float: %+.2f %+.2f %+.2f %+.2f %+.2f %+.2f %+.2f %+.2f\n", wref[0]/0.05, wref[16]/0.05, wref[32]/0.05, wref[48]/0.05, wref[64]/0.05, wref[80]/0.05, wref[96]/0.05, wref[112]/0.05);
    printf("w-by-q2: %d %d %d %d %d %d %d %d\n", (cw->q[32]&0xF)-8, ((cw->q[32]>>4)&0xF)-8, ((cw->q[32]>>8)&0xF)-8, ((cw->q[32]>>12)&0xF)-8, (cw->q[48]&0xF)-8, ((cw->q[48]>>4)&0xF)-8, ((cw->q[48]>>8)&0xF)-8, ((cw->q[48]>>12)&0xF)-8);
    printf("w-by-wref2: %+.2f %+.2f %+.2f %+.2f %+.2f %+.2f %+.2f %+.2f\n", wref[128]/0.05, wref[144]/0.05, wref[160]/0.05, wref[176]/0.05, wref[192]/0.05, wref[208]/0.05, wref[224]/0.05, wref[240]/0.05);
    printf("q[128]=%04x wref[512..515]/0.1: %+.2f %+.2f %+.2f %+.2f\n", cw->q[128], wref[512]/0.1, wref[513]/0.1, wref[514]/0.1, wref[515]/0.1);
    printf("q[128] nibbles: %d %d %d %d\n", (cw->q[128]&0xF)-8, ((cw->q[128]>>4)&0xF)-8, ((cw->q[128]>>8)&0xF)-8, ((cw->q[128]>>12)&0xF)-8);
    printf("raw w[20..23]: %02x %02x %02x %02x\n", w[20], w[21], w[22], w[23]);
    printf("q[0]=%04x q[16]=%04x q[32]=%04x  d[0]=%04x d[16]=%04x\n",
           cw->q[0], cw->q[16], cw->q[32], cw->d[0], cw->d[16]);
    printf("wref row0: %f %f %f %f | x[0..3]: %f %f %f %f\n",
           wref[0],wref[1],wref[2],wref[3], x[0],x[1],x[2],x[3]);
    return 0;
}
