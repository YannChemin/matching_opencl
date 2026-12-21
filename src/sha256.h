/* SPDX-License-Identifier: Unlicense */

/* SHA-256 (FIPS 180-4) for the checkpoint digests of the weight
 * downloads: self-contained, the library keeps no crypto dependency. */

#ifndef MATCHCL_SHA256_H
#define MATCHCL_SHA256_H

#include <stddef.h>
#include <stdint.h>

struct sha256 {
    uint32_t h[8];   /* chaining values */
    uint64_t nbytes; /* bytes fed so far */
    unsigned char buf[64];
    size_t nbuf; /* bytes in buf, waiting for a full block */
};

void sha256_init(struct sha256 *c);
void sha256_update(struct sha256 *c, const void *data, size_t n);
void sha256_final(struct sha256 *c, unsigned char out[static 32]);

/* Lowercase hex of a digest, 64 characters plus the NUL. */
void sha256_hex(const unsigned char digest[static 32], char out[static 65]);

#endif /* MATCHCL_SHA256_H */