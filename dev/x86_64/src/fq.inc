/*
 * Copyright (c) The mlkem-native project authors
 * SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
 */

/*
 * This file is derived from the public domain
 * AVX2 Kyber implementation @[REF_AVX2].
 */

.macro red16 r, rs=0, x=12
vpmulhw %ymm1,%ymm\r,%ymm\x
.if \rs
vpmulhrsw %ymm\rs,%ymm\x,%ymm\x
.else
vpsraw $10,%ymm\x,%ymm\x
.endif
vpmullw %ymm0,%ymm\x,%ymm\x
vpsubw %ymm\x,%ymm\r,%ymm\r
.endm

.macro csubq r, x=12
vpsubw %ymm0,%ymm\r,%ymm\r
vpsraw $15,%ymm\r,%ymm\x
vpand %ymm0,%ymm\x,%ymm\x
vpaddw %ymm\x,%ymm\r,%ymm\r
.endm

.macro caddq r, x=12
vpsraw $15,%ymm\r,%ymm\x
vpand %ymm0,%ymm\x,%ymm\x
vpaddw %ymm\x,%ymm\r,%ymm\r
.endm

/* NTTRU (signed Barrett) multiplication between b and ah,
 * with Barrett twist of ah in al.
 *   ah = c (signed canonical, |c| < q/2)
 *   al = round(c * 2^15 / q)  (Barrett twist)
 * Result: b * c mod q (in signed canonical range). */
.macro fqmulprecomp al, ah, b, x=12
vpmulhrsw %ymm\al,%ymm\b,%ymm\x
vpmullw %ymm\ah,%ymm\b,%ymm\b
vpmullw %ymm0,%ymm\x,%ymm\x
vpsubw %ymm\x,%ymm\b,%ymm\b
.endm
