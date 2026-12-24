// burn <threads> <seconds> <avx|int>: one thread per physical core first (cpu 0..), register-only work, no memory traffic
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static volatile int stop; static int avx; static volatile double sink;
__attribute__((target("avx2,fma"))) static void vec(void){ __m256 a[10], m=_mm256_set1_ps(0.999999f), c=_mm256_set1_ps(1e-6f); for(int i=0;i<10;i++)a[i]=_mm256_set1_ps(1.f+i);
  while(!stop) for(int k=0;k<4096;k++) for(int i=0;i<10;i++) a[i]=_mm256_fmadd_ps(a[i],m,c);
  float o[8]; __m256 s=a[0]; for(int i=1;i<10;i++) s=_mm256_add_ps(s,a[i]); _mm256_storeu_ps(o,s); sink+=o[0]; }
static void scalar(void){ unsigned long x=88172645463325252UL; while(!stop) for(int k=0;k<4096;k++){ x^=x<<13; x^=x>>7; x^=x<<17; } sink+=x; }
static void*run(void*p){ cpu_set_t s; CPU_ZERO(&s); CPU_SET((long)p,&s); pthread_setaffinity_np(pthread_self(),sizeof s,&s); if(avx)vec(); else scalar(); return 0; }
int main(int c,char**v){ int n=atoi(v[1]); avx=!strcmp(v[3],"avx"); pthread_t t[64]; for(long i=0;i<n;i++) pthread_create(&t[i],0,run,(void*)i); sleep(atoi(v[2])); stop=1; for(int i=0;i<n;i++) pthread_join(t[i],0); }
