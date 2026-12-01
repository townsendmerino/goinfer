// NEON read-only DRAM bandwidth ladder for Apple Silicon: the arm64 counterpart of scripts/readbw.c.
// build: clang -O3 scripts/readbw_arm64.c -o readbw_arm64 && ./readbw_arm64 [MiB] [reps]
//
// macOS cannot pin a thread to a core. It places threads by QoS class: QOS_CLASS_USER_INTERACTIVE threads go to the
// performance cores first and spill to the efficiency cores only when those are busy; QOS_CLASS_BACKGROUND threads run on
// the efficiency cores only. So the ladder runs twice: "default" (user-interactive; 1..P threads are P cores, beyond P
// spill to E) and "E only" (background). The core counts are read from hw.perflevel0/1.physicalcpu.
// Each cell is the median of reps passes; each pass streams the whole buffer once, split into one contiguous slice per thread.
#include <arm_neon.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

typedef struct {
	const uint8_t *p, *e;
	qos_class_t qos;
	volatile int *go;
	uint64_t out;
} job_t;

static double now(void) {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
	return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void *worker(void *arg) {
	job_t *j = arg;
	pthread_set_qos_class_self_np(j->qos, 0);
	while (!*j->go) {
	}
	uint8x16_t a0 = vdupq_n_u8(0), a1 = a0, a2 = a0, a3 = a0;
	for (const uint8_t *p = j->p; p < j->e; p += 128) {
		uint8x16x4_t x = vld1q_u8_x4(p);
		uint8x16x4_t y = vld1q_u8_x4(p + 64);
		a0 = veorq_u8(a0, veorq_u8(x.val[0], y.val[0]));
		a1 = veorq_u8(a1, veorq_u8(x.val[1], y.val[1]));
		a2 = veorq_u8(a2, veorq_u8(x.val[2], y.val[2]));
		a3 = veorq_u8(a3, veorq_u8(x.val[3], y.val[3]));
	}
	uint8x16_t a = veorq_u8(veorq_u8(a0, a1), veorq_u8(a2, a3));
	j->out = vgetq_lane_u64(vreinterpretq_u64_u8(a), 0) ^ vgetq_lane_u64(vreinterpretq_u64_u8(a), 1);
	return NULL;
}

static uint64_t sink;

static double pass(const uint8_t *buf, size_t n, int threads, qos_class_t qos) {
	pthread_t th[64];
	job_t jobs[64];
	volatile int go = 0;
	size_t per = (n / threads) & ~(size_t)127;
	for (int t = 0; t < threads; t++) {
		jobs[t] = (job_t){.p = buf + per * t, .e = buf + per * (t + 1), .qos = qos, .go = &go};
		pthread_create(&th[t], NULL, worker, &jobs[t]);
	}
	struct timespec settle = {0, 2000000}; // let every thread reach its spin before the clock starts
	nanosleep(&settle, NULL);
	double t0 = now();
	go = 1;
	for (int t = 0; t < threads; t++) {
		pthread_join(th[t], NULL);
		sink ^= jobs[t].out;
	}
	return (double)(per * threads) / (now() - t0) / 1e9;
}

static int cmp(const void *a, const void *b) {
	double x = *(const double *)a, y = *(const double *)b;
	return (x > y) - (x < y);
}

static int sysint(const char *name) {
	int v = 0;
	size_t sz = sizeof v;
	if (sysctlbyname(name, &v, &sz, NULL, 0) != 0) return 0;
	return v;
}

int main(int argc, char **argv) {
	size_t mib = argc > 1 ? strtoul(argv[1], NULL, 10) : 2048;
	int reps = argc > 2 ? atoi(argv[2]) : 7;
	int pc = sysint("hw.perflevel0.physicalcpu"), ec = sysint("hw.perflevel1.physicalcpu");
	int total = pc + ec;
	if (total <= 0 || total > 64) total = 8;
	size_t n = mib << 20;
	uint8_t *buf;
	if (posix_memalign((void **)&buf, 16384, n) != 0) return 1;
	for (size_t i = 0; i < n; i++) buf[i] = (uint8_t)(i * 131 + 7);
	char model[128] = {0};
	size_t ms = sizeof model;
	sysctlbyname("machdep.cpu.brand_string", model, &ms, NULL, 0);
	printf("readbw_arm64: %s, %d P + %d E cores, buffer %zu MiB, median of %d\n", model, pc, ec, mib, reps);
	struct {
		const char *name;
		qos_class_t qos;
		int maxT;
	} ladders[] = {{"default (P first, then E)", QOS_CLASS_USER_INTERACTIVE, total}, {"E only (background QoS)", QOS_CLASS_BACKGROUND, ec > 0 ? ec : 1}};
	for (int l = 0; l < 2; l++) {
		printf("%-28s", ladders[l].name);
		for (int t = 1; t <= ladders[l].maxT; t++) {
			double v[64];
			pass(buf, n, t, ladders[l].qos); // warm
			for (int r = 0; r < reps; r++) v[r] = pass(buf, n, t, ladders[l].qos);
			qsort(v, reps, sizeof v[0], cmp);
			printf(" %d:%.1f", t, v[reps / 2]);
			fflush(stdout);
		}
		printf("  GB/s\n");
	}
	if (sink == 42) printf("%llu\n", (unsigned long long)sink);
	return 0;
}
