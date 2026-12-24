// memburn <threads> <seconds> <read|copy|mix>: each thread walks its own 128 MiB; mix does 8 fused multiply-adds per 32 bytes read
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define N (128L<<20)
static volatile int stop; static int mode; static volatile double sink; static long done[64]; static pthread_barrier_t bar;
__attribute__((target("avx2,fma"))) static void*run(void*p){ long id=(long)p; cpu_set_t s; CPU_ZERO(&s); CPU_SET(id,&s); pthread_setaffinity_np(pthread_self(),sizeof s,&s);
  char*a=aligned_alloc(64,N),*b=mode==1?aligned_alloc(64,N):0; memset(a,1,N); if(b)memset(b,1,N); pthread_barrier_wait(&bar);
  __m256 t[8]; for(int i=0;i<8;i++)t[i]=_mm256_set1_ps(i); __m256i x=_mm256_setzero_si256(); __m256 m=_mm256_set1_ps(.999f);
  while(!stop){ for(long o=0;o<N&&!stop;o+=1<<20){ char*q=a+o;
      if(mode==1) for(long k=0;k<1<<20;k+=32) _mm256_stream_si256((__m256i*)(b+o+k),_mm256_load_si256((__m256i*)(q+k)));
      else if(mode==0) for(long k=0;k<1<<20;k+=64) x=_mm256_xor_si256(x,_mm256_load_si256((__m256i*)(q+k)));
      else for(long k=0;k<1<<20;k+=32){ __m256 v=_mm256_load_ps((float*)(q+k)); for(int i=0;i<8;i++) t[i]=_mm256_fmadd_ps(t[i],m,v); }
      done[id]+=1<<20; } }
  float o[8]; for(int i=1;i<8;i++)t[0]=_mm256_add_ps(t[0],t[i]); _mm256_storeu_ps(o,_mm256_add_ps(t[0],_mm256_cvtepi32_ps(x))); sink+=o[0]; return 0; }
int main(int c,char**v){ int n=atoi(v[1]); mode=!strcmp(v[3],"read")?0:!strcmp(v[3],"copy")?1:2; pthread_barrier_init(&bar,0,n+1); pthread_t t[64]; for(long i=0;i<n;i++) pthread_create(&t[i],0,run,(void*)i);
  pthread_barrier_wait(&bar); sleep(atoi(v[2])); long s=0; for(int i=0;i<n;i++) s+=done[i]; stop=1; for(int i=0;i<n;i++) pthread_join(t[i],0); fprintf(stderr,"%.1f\n",s/1e9/atoi(v[2])); }
