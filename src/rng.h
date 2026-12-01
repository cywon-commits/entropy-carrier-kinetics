// xoshiro256** seeded by splitmix64
#ifndef RNG_H
#define RNG_H
#include <stdint.h>
static uint64_t rs[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t nx(void) {
  uint64_t r = rotl(rs[1] * 5, 7) * 9, t = rs[1] << 17;
  rs[2] ^= rs[0]; rs[3] ^= rs[1]; rs[1] ^= rs[2]; rs[0] ^= rs[3]; rs[2] ^= t; rs[3] = rotl(rs[3], 45);
  return r;
}
static inline double ur(void) { return (nx() >> 11) * (1.0 / 9007199254740992.0); }           // [0,1)
static inline double urp(void) { return ((nx() >> 11) + 1) * (1.0 / 9007199254740992.0); }    // (0,1]
static inline uint64_t ubelow(uint64_t n) { return (uint64_t)(ur() * (double)n); }
static void seed_rng(uint64_t seed) {
  uint64_t z = seed;
  for (int i = 0; i < 4; i++) {
    z += 0x9E3779B97F4A7C15ULL; uint64_t y = z;
    y = (y ^ (y >> 30)) * 0xBF58476D1CE4E5B9ULL; y = (y ^ (y >> 27)) * 0x94D049BB133111EBULL;
    rs[i] = y ^ (y >> 31);
  }
}
#endif
