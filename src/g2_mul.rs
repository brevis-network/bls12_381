//! Variable-time $\mathbb{G}_2$ arithmetic for the zkVM, where the prover knows every input
//! anyway: the addition of two affine points, a windowed single multiplication, a multiscalar
//! multiplication that splits each scalar into four 64-bit digits with the $\psi$ endomorphism
//! before Straus or Pippenger, the subgroup check, and the clearing of the cofactor.
//!
//! The algorithms run over [`G2Ops`]: projective points off the zkVM, and in it [`RawG2`], affine
//! points in canonical coordinates whose additions and doublings are the G2 precompiles.

// Off the zkVM the canonical-coordinate path only runs in the tests.
#![cfg_attr(not(target_os = "zkvm"), allow(dead_code))]

#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};

use crate::fp::Fp;
use crate::fp2::Fp2;
use crate::g2::{G2Affine, G2Projective};
#[cfg(feature = "alloc")]
use crate::Scalar;
use subtle::Choice;

#[cfg(target_os = "zkvm")]
use pico_patch_libs::{syscall_bls12381_g2_add, syscall_bls12381_g2_double};

/// The group operations the algorithms need.
pub(crate) trait G2Ops: Copy {
    fn identity() -> Self;
    fn from_affine(p: &G2Affine) -> Self;
    fn plus(&self, other: &Self) -> Self;
    fn twice(&self) -> Self;
    fn negated(&self) -> Self;
    fn into_projective(self) -> G2Projective;
}

impl G2Ops for G2Projective {
    fn identity() -> Self {
        G2Projective::identity()
    }
    fn from_affine(p: &G2Affine) -> Self {
        G2Projective::from(p)
    }
    fn plus(&self, other: &Self) -> Self {
        self + other
    }
    fn twice(&self) -> Self {
        self.double()
    }
    fn negated(&self) -> Self {
        -self
    }
    fn into_projective(self) -> G2Projective {
        self
    }
}

/// An affine point as the G2 precompiles take it: `x.c0, x.c1, y.c0, y.c1`, six canonical
/// little-endian limbs each, or the point at infinity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RawG2 {
    limbs: [u64; 24],
    infinity: bool,
}

/// `f`'s canonical limbs.
pub(crate) fn fp_to_canonical(f: &Fp) -> [u64; 6] {
    f.canonical().0
}

/// The field element of canonical limbs.
pub(crate) fn fp_from_canonical(limbs: &[u64]) -> Fp {
    Fp::from_canonical(limbs.try_into().unwrap())
}

/// `p - a` for a canonical nonzero `a`.
pub(crate) fn neg_canonical(a: &[u64]) -> [u64; 6] {
    let mut out = [0u64; 6];
    let mut borrow = 0u64;
    for i in 0..6 {
        let (d, b1) = crate::fp::MODULUS[i].overflowing_sub(a[i]);
        let (d, b2) = d.overflowing_sub(borrow);
        out[i] = d;
        borrow = u64::from(b1 | b2);
    }
    out
}

impl RawG2 {
    const IDENTITY: RawG2 = RawG2 {
        limbs: [0; 24],
        infinity: true,
    };

    /// Coordinate `i` of `x.c0, x.c1, y.c0, y.c1`.
    fn coord(&self, i: usize) -> &[u64] {
        &self.limbs[6 * i..6 * i + 6]
    }

    fn x(&self) -> &[u64] {
        &self.limbs[..12]
    }

    fn y(&self) -> &[u64] {
        &self.limbs[12..]
    }

    fn to_affine(self) -> G2Affine {
        if self.infinity {
            return G2Affine::identity();
        }
        let c = |i: usize| fp_from_canonical(self.coord(i));
        G2Affine {
            x: Fp2 { c0: c(0), c1: c(1) },
            y: Fp2 { c0: c(2), c1: c(3) },
            infinity: Choice::from(0),
        }
    }

    /// `self + other` for `self.x != other.x`.
    fn add_distinct(&self, other: &Self) -> Self {
        #[cfg(target_os = "zkvm")]
        {
            let mut limbs = self.limbs;
            unsafe { syscall_bls12381_g2_add(&mut limbs, &other.limbs) };
            RawG2 {
                limbs,
                infinity: false,
            }
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            assert!(
                !self.infinity && !other.infinity,
                "the add syscall has no point at infinity"
            );
            assert!(self.x() != other.x(), "the add syscall refuses equal x");
            let sum = G2Projective::from(self.to_affine()) + G2Projective::from(other.to_affine());
            RawG2::from_affine(&G2Affine::from(sum))
        }
    }

    /// `2 self` for `self.y != 0`.
    fn double_nonzero_y(&self) -> Self {
        #[cfg(target_os = "zkvm")]
        {
            let mut limbs = self.limbs;
            unsafe { syscall_bls12381_g2_double(&mut limbs) };
            RawG2 {
                limbs,
                infinity: false,
            }
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            assert!(
                !self.infinity,
                "the double syscall has no point at infinity"
            );
            assert!(
                self.y().iter().any(|&l| l != 0),
                "the double syscall refuses y = 0"
            );
            RawG2::from_affine(&G2Affine::from(
                G2Projective::from(self.to_affine()).double(),
            ))
        }
    }
}

impl RawG2 {
    /// Panics unless `other = -self`. Out of line, so that [`G2Ops::plus`], the inner loop of the
    /// multiplications, carries only a call for it.
    #[cold]
    #[inline(never)]
    fn assert_opposite(&self, other: &Self) {
        assert!(
            self.negated() == *other,
            "two points of the curve with one x are equal or opposite"
        );
    }
}

impl G2Ops for RawG2 {
    fn identity() -> Self {
        RawG2::IDENTITY
    }
    fn from_affine(p: &G2Affine) -> Self {
        if bool::from(p.infinity) {
            return RawG2::IDENTITY;
        }
        let mut limbs = [0u64; 24];
        for (i, f) in [p.x.c0, p.x.c1, p.y.c0, p.y.c1].iter().enumerate() {
            limbs[6 * i..6 * i + 6].copy_from_slice(&fp_to_canonical(f));
        }
        RawG2 {
            limbs,
            infinity: false,
        }
    }

    fn plus(&self, other: &Self) -> Self {
        if self.infinity {
            *other
        } else if other.infinity {
            *self
        } else if self.x() != other.x() {
            self.add_distinct(other)
        } else if self.y() == other.y() {
            self.twice()
        } else {
            // The same x and another y. On the curve that leaves only `other = -self`.
            self.assert_opposite(other);
            RawG2::IDENTITY
        }
    }

    fn twice(&self) -> Self {
        if self.infinity || self.y().iter().all(|&l| l == 0) {
            RawG2::IDENTITY
        } else {
            self.double_nonzero_y()
        }
    }

    fn negated(&self) -> Self {
        if self.infinity {
            return *self;
        }
        let mut out = *self;
        for c in 2..4 {
            let y = self.coord(c);
            if y.iter().any(|&l| l != 0) {
                out.limbs[6 * c..6 * c + 6].copy_from_slice(&neg_canonical(y));
            }
        }
        out
    }

    fn into_projective(self) -> G2Projective {
        G2Projective::from(self.to_affine())
    }
}

/// `p + q` for two points on the curve, in the subgroup or not, as [`G2Affine::add_affine`]
/// computes it in the zkVM: the add precompile for two different `x`, the double precompile for
/// `p = q`, neither for `p = -q` or a point at infinity.
pub(crate) fn add_on_precompiles(p: &G2Affine, q: &G2Affine) -> G2Affine {
    RawG2::from_affine(p)
        .plus(&RawG2::from_affine(q))
        .to_affine()
}

/// The accumulator the zkVM proves with, and projective points elsewhere.
#[cfg(target_os = "zkvm")]
type Native = RawG2;
#[cfg(not(target_os = "zkvm"))]
type Native = G2Projective;

/// `acc + t`, `t` when there is no `acc` yet.
fn add_to<A: G2Ops>(acc: Option<A>, t: &A) -> A {
    match acc {
        Some(a) => a.plus(t),
        None => *t,
    }
}

/// `[k] p` for `k` as little-endian bytes of any length, with 4-bit windows.
pub(crate) fn multiply_windowed<A: G2Ops>(p: A, by: &[u8]) -> A {
    let mut table = [p; 15];
    for i in 1..15 {
        table[i] = table[i - 1].plus(&p);
    }
    let mut acc: Option<A> = None;
    for byte in by.iter().rev() {
        for nibble in [byte >> 4, byte & 0xf] {
            if let Some(a) = acc.as_mut() {
                for _ in 0..4 {
                    *a = a.twice();
                }
            }
            if nibble != 0 {
                let t = &table[nibble as usize - 1];
                acc = Some(add_to(acc, t));
            }
        }
    }
    acc.unwrap_or_else(A::identity)
}

/// `[|x|] p` by double-and-add, 63 doublings and 5 additions: $|x|$ has six bits set, too few
/// for the table of [`multiply_windowed`] to pay for itself.
pub(crate) fn mul_by_abs_x<A: G2Ops>(p: &A) -> A {
    let mut acc = *p;
    for bit in (0..63 - X.leading_zeros()).rev() {
        acc = acc.twice();
        if (X >> bit) & 1 == 1 {
            acc = acc.plus(p);
        }
    }
    acc
}

/// Whether `[x] p = psi(p)`, as [`G2Affine::is_torsion_free`] checks it: `[|x|] p = -psi(p)`.
#[cfg(test)]
pub(crate) fn is_torsion_free_with<A: G2Ops + PartialEq>(p: &G2Affine) -> bool {
    mul_by_abs_x(&A::from_affine(p)) == A::from_affine(&psi_affine(p)).negated()
}

impl G2Projective {
    /// `[k]self` for `k` as little-endian bytes of any length, in variable time. Unlike the
    /// multiexponentiation, `self` need not be in $\mathbb{G}_2$.
    pub(crate) fn multiply_vartime(&self, by: &[u8]) -> G2Projective {
        #[cfg(target_os = "zkvm")]
        let p = RawG2::from_affine(&G2Affine::from(self));
        #[cfg(not(target_os = "zkvm"))]
        let p = *self;
        multiply_windowed::<Native>(p, by).into_projective()
    }

    /// Variable-base multiscalar multiplication $\sum_i \[s_i\] P_i$, in variable time.
    ///
    /// Every point must be in $\mathbb{G}_2$ (as [`G2Affine::is_torsion_free`] checks): the
    /// scalars are split with $\psi$, which acts as $\[x\]$ only there. `points` and `scalars`
    /// pair up to the shorter of the two.
    #[cfg(feature = "alloc")]
    pub fn msm_variable_base(points: &[G2Affine], scalars: &[Scalar]) -> G2Projective {
        msm::<Native>(points, scalars).into_projective()
    }
}

/// [`G2Projective::msm_variable_base`] over `A`.
#[cfg(feature = "alloc")]
pub(crate) fn msm<A: G2Ops>(points: &[G2Affine], scalars: &[Scalar]) -> A {
    let (bases, digits) = gls_split(points, scalars);
    let bases: Vec<A> = bases.iter().map(A::from_affine).collect();
    if bases.is_empty() {
        return A::identity();
    }
    match best_method(bases.len()) {
        Method::Straus(w) => straus(&bases, &digits, w),
        Method::Pippenger(c) => pippenger(&bases, &digits, c),
    }
}

/// $|x|$, the BLS parameter: on $\mathbb{G}_2$, $\psi = \[x\] = \[-|x|\]$.
const X: u64 = crate::BLS_X;

/// `k` in base $|x|$: four digits below $2^{64}$, as $q = x^4 - x^2 + 1 < |x|^4$.
#[cfg(feature = "alloc")]
fn gls_digits(k: &Scalar) -> [u64; 4] {
    let bytes = k.to_bytes();
    let mut limbs = [0u64; 4];
    for (limb, chunk) in limbs.iter_mut().zip(bytes.chunks_exact(8)) {
        *limb = u64::from_le_bytes(chunk.try_into().unwrap());
    }
    let mut digits = [0u64; 4];
    for digit in digits.iter_mut() {
        let mut rem = 0u128;
        for limb in limbs.iter_mut().rev() {
            let cur = (rem << 64) | u128::from(*limb);
            *limb = (cur / u128::from(X)) as u64;
            rem = cur % u128::from(X);
        }
        *digit = rem as u64;
    }
    debug_assert_eq!(limbs, [0; 4]);
    digits
}

/// $\psi$ of an affine point, which stays affine: $\psi$ maps $z = 1$ to $z = 1$.
pub(crate) fn psi_affine(p: &G2Affine) -> G2Affine {
    let q = G2Projective::from(p).psi();
    G2Affine {
        x: q.x,
        y: q.y,
        infinity: p.infinity,
    }
}

/// $\psi^2$ of an affine point, which stays affine as for [`psi_affine`].
pub(crate) fn psi2_affine(p: &G2Affine) -> G2Affine {
    let q = G2Projective::from(p).psi2();
    G2Affine {
        x: q.x,
        y: q.y,
        infinity: p.infinity,
    }
}

/// [`G2Projective::clear_cofactor`] over `A`, for a point of the curve in $\mathbb{G}_2$ or not:
/// $\psi^2(2P) + \[x^2 - x - 1\] P + \[x - 1\] \psi(P)$, with $\[x\] = -\[|x|\]$.
///
/// Outside $\mathbb{G}_2$, $\psi$ is not $\[x\]$, and nothing here takes it to be. $\psi^2(2P)$
/// is $\[2\] \psi^2(P)$: $\psi$ is an endomorphism of the whole curve.
pub(crate) fn clear_cofactor_with<A: G2Ops>(p: &G2Affine) -> A {
    let point = A::from_affine(p);
    let t1 = mul_by_abs_x(&point).negated(); // [x] P
    let t2 = A::from_affine(&psi_affine(p)); // psi(P)
    A::from_affine(&psi2_affine(p))
        .twice() // psi^2(2P)
        .plus(&mul_by_abs_x(&t1.plus(&t2)).negated()) // + [x^2] P + [x] psi(P)
        .plus(&t1.negated()) // + [x^2 - x] P + [x] psi(P)
        .plus(&t2.negated()) // + [x^2 - x] P + [x - 1] psi(P)
        .plus(&point.negated()) // + [x^2 - x - 1] P + [x - 1] psi(P)
}

/// `(P, k)` pairs as `([|x|^i] P, digit_i)`: $[|x|] P = -\psi(P)$. Pairs whose point is the
/// identity, and digits that are zero, are dropped.
#[cfg(feature = "alloc")]
fn gls_split(points: &[G2Affine], scalars: &[Scalar]) -> (Vec<G2Affine>, Vec<u64>) {
    let mut bases = Vec::with_capacity(4 * points.len());
    let mut digits = Vec::with_capacity(4 * points.len());
    for (p, k) in points.iter().zip(scalars) {
        if bool::from(p.infinity) {
            continue;
        }
        let mut base = *p;
        for (i, d) in gls_digits(k).into_iter().enumerate() {
            if i > 0 {
                base = -psi_affine(&base);
            }
            if d != 0 {
                bases.push(base);
                digits.push(d);
            }
        }
    }
    (bases, digits)
}

#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq)]
enum Method {
    /// Interleaved width-`w` NAF.
    Straus(u32),
    /// Buckets over `c`-bit windows.
    Pippenger(u32),
}

/// The cheaper method for `m` 64-bit digits, by a cost model in tenths of an addition.
#[cfg(feature = "alloc")]
fn best_method(m: usize) -> Method {
    const ADD: u64 = 10;
    const DOUBLE: u64 = 6;
    let m = m as u64;
    let straus = (2..=7).map(|w| {
        let table = 1u64 << (w - 2);
        // per digit: a table of one doubling and `table - 1` additions, then about 65 / (w + 1)
        // additions; 64 doublings shared
        let cost =
            m * (DOUBLE + ADD * (table - 1)) + m * 65 * ADD / (u64::from(w) + 1) + 64 * DOUBLE;
        (cost, Method::Straus(w))
    });
    let pippenger = (2..=16).map(|c| {
        let windows = (64 + u64::from(c) - 1) / u64::from(c);
        // per window: one addition per digit and two per bucket; 64 doublings in all
        let cost = ADD * windows * (m + 2 * (1 << c)) + 64 * DOUBLE;
        (cost, Method::Pippenger(c))
    });
    straus
        .chain(pippenger)
        .min_by_key(|(cost, _)| *cost)
        .map(|(_, method)| method)
        .unwrap()
}

/// Width-`w` NAF of `k`, least significant digit first: odd digits below $2^{w-1}$ in size.
#[cfg(feature = "alloc")]
fn wnaf(k: u64, w: u32) -> ([i8; 66], usize) {
    let mut k = u128::from(k);
    let mut out = [0i8; 66];
    let mut len = 0;
    while k != 0 {
        if k & 1 == 1 {
            let mut d = (k & ((1 << w) - 1)) as i32;
            if d >= 1 << (w - 1) {
                d -= 1 << w;
            }
            out[len] = d as i8;
            if d > 0 {
                k -= d as u128;
            } else {
                k += (-d) as u128;
            }
        }
        len += 1;
        k >>= 1;
    }
    (out, len)
}

/// Interleaved width-`w` NAF: one shared chain of 64 doublings.
#[cfg(feature = "alloc")]
fn straus<A: G2Ops>(bases: &[A], digits: &[u64], w: u32) -> A {
    let half = 1usize << (w - 2);
    // table[j * half + i] = [2i + 1] bases[j]
    let mut table = Vec::with_capacity(bases.len() * half);
    for p in bases {
        let twice = p.twice();
        table.push(*p);
        for _ in 1..half {
            let next = table[table.len() - 1].plus(&twice);
            table.push(next);
        }
    }
    let nafs: Vec<_> = digits.iter().map(|&d| wnaf(d, w)).collect();
    let len = nafs.iter().map(|(_, len)| *len).max().unwrap_or(0);
    let mut acc: Option<A> = None;
    for i in (0..len).rev() {
        if let Some(a) = acc.as_mut() {
            *a = a.twice();
        }
        for (j, (naf, _)) in nafs.iter().enumerate() {
            let d = naf[i];
            if d == 0 {
                continue;
            }
            let t = &table[j * half + (d.unsigned_abs() as usize >> 1)];
            let t = if d < 0 { t.negated() } else { *t };
            acc = Some(add_to(acc, &t));
        }
    }
    acc.unwrap_or_else(A::identity)
}

/// Pippenger's bucket method over `c`-bit windows of the 64-bit digits.
#[cfg(feature = "alloc")]
fn pippenger<A: G2Ops>(bases: &[A], digits: &[u64], c: u32) -> A {
    let windows = (64 + c - 1) / c;
    let mask = (1u64 << c) - 1;
    let mut total: Option<A> = None;
    let mut buckets: Vec<Option<A>> = vec![None; mask as usize];
    for window in (0..windows).rev() {
        if let Some(t) = total.as_mut() {
            for _ in 0..c {
                *t = t.twice();
            }
        }
        buckets.iter_mut().for_each(|b| *b = None);
        for (p, &d) in bases.iter().zip(digits) {
            let b = (d >> (window * c)) & mask;
            if b != 0 {
                let bucket = &mut buckets[b as usize - 1];
                *bucket = Some(add_to(*bucket, p));
            }
        }
        // sum_b [b] bucket_b, as a running sum from the top bucket down
        let mut running: Option<A> = None;
        let mut sum: Option<A> = None;
        for bucket in buckets.iter().rev() {
            if let Some(b) = bucket {
                running = Some(add_to(running, b));
            }
            if let Some(r) = running {
                sum = Some(add_to(sum, &r));
            }
        }
        if let Some(s) = sum {
            total = Some(add_to(total, &s));
        }
    }
    total.unwrap_or_else(A::identity)
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::Scalar;
    use ff::Field;
    use group::Group;
    use rand_core::SeedableRng;
    use rand_xorshift::XorShiftRng;

    fn rng() -> XorShiftRng {
        XorShiftRng::from_seed([
            0x59, 0x62, 0xbe, 0x5d, 0x76, 0x3d, 0x31, 0x8d, 0x17, 0xdb, 0x37, 0x32, 0x54, 0x06,
            0xbc, 0xe5,
        ])
    }

    fn edge_scalars() -> Vec<Scalar> {
        let x = Scalar::from(X);
        vec![
            Scalar::zero(),
            Scalar::one(),
            -Scalar::one(),
            x,
            x - Scalar::one(),
            x * x,
            x * x * x,
            x * x * x - Scalar::one(),
            Scalar::from(u64::MAX),
        ]
    }

    #[test]
    fn psi_squared_is_psi2_and_psi_is_minus_x() {
        let mut rng = rng();
        for _ in 0..4 {
            let p = G2Projective::random(&mut rng);
            assert_eq!(p.psi().psi(), p.psi2());
            assert_eq!(-p.psi(), p * Scalar::from(X));
        }
    }

    #[test]
    fn gls_digits_recompose() {
        let mut rng = rng();
        let x = Scalar::from(X);
        let scalars = edge_scalars()
            .into_iter()
            .chain((0..64).map(|_| Scalar::random(&mut rng)));
        for k in scalars {
            let d = gls_digits(&k);
            let back = d
                .iter()
                .rev()
                .fold(Scalar::zero(), |acc, &d| acc * x + Scalar::from(d));
            assert_eq!(back, k);
        }
    }

    #[test]
    fn wnaf_recomposes() {
        for w in 2..=7 {
            for k in [0, 1, 2, 3, 7, 0x8000_0000_0000_0000, u64::MAX, X, X - 1] {
                let (naf, len) = wnaf(k, w);
                let back = naf[..len]
                    .iter()
                    .rev()
                    .fold(0i128, |acc, &d| 2 * acc + i128::from(d));
                assert_eq!(back, i128::from(k), "k {k:#x} w {w}");
                assert!(naf[..len]
                    .iter()
                    .all(|&d| d == 0 || (d % 2 != 0 && i32::from(d).abs() < 1 << (w - 1))));
            }
        }
    }

    #[test]
    fn raw_points_round_trip_and_negate() {
        let mut rng = rng();
        for _ in 0..4 {
            let p = G2Affine::from(G2Projective::random(&mut rng));
            let raw = RawG2::from_affine(&p);
            assert_eq!(raw.to_affine(), p);
            assert_eq!(raw.negated().to_affine(), -p);
        }
        let id = RawG2::from_affine(&G2Affine::identity());
        assert_eq!(id, RawG2::IDENTITY);
        assert_eq!(id.negated(), id);
    }

    #[test]
    fn raw_arithmetic_covers_every_case() {
        let mut rng = rng();
        let p = RawG2::from_affine(&G2Affine::from(G2Projective::random(&mut rng)));
        let q = RawG2::from_affine(&G2Affine::from(G2Projective::random(&mut rng)));
        let id = RawG2::IDENTITY;
        let proj = |r: RawG2| r.into_projective();
        assert_eq!(proj(p.plus(&q)), proj(p) + proj(q));
        assert_eq!(p.plus(&p), p.twice());
        assert_eq!(proj(p.twice()), proj(p).double());
        assert_eq!(p.plus(&p.negated()), id);
        assert_eq!(p.plus(&id), p);
        assert_eq!(id.plus(&p), p);
        assert_eq!(id.twice(), id);
    }

    fn fp(value: u64) -> Fp {
        let mut bytes = [0u8; 48];
        bytes[40..].copy_from_slice(&value.to_be_bytes());
        Fp::from_bytes(&bytes).unwrap()
    }

    /// The point of the curve at `x = c0 + c1 u`, when there is one.
    fn with_x(c0: u64, c1: u64) -> Option<G2Affine> {
        let x = Fp2 {
            c0: fp(c0),
            c1: fp(c1),
        };
        // y^2 = x^3 + 4(u + 1)
        let b = Fp2 {
            c0: fp(4),
            c1: fp(4),
        };
        let y = Option::<Fp2>::from((x.square() * x + b).sqrt())?;
        let p = G2Affine {
            x,
            y,
            infinity: Choice::from(0),
        };
        assert!(bool::from(p.is_on_curve()));
        Some(p)
    }

    /// A point on the curve and outside the subgroup, from the first small `x` with a `y`.
    fn outside_the_subgroup() -> G2Affine {
        (1u64..)
            .find_map(|i| with_x(i, 0).filter(|p| !bool::from(p.is_torsion_free())))
            .unwrap()
    }

    #[test]
    fn add_affine_is_the_group_addition_on_both_paths() {
        let mut rng = rng();
        let p = G2Affine::from(G2Projective::random(&mut rng));
        let q = G2Affine::from(G2Projective::random(&mut rng));
        let (r, id) = (outside_the_subgroup(), G2Affine::identity());
        for (a, b) in [
            (p, q),
            (p, p),
            (p, -p),
            (p, id),
            (id, p),
            (id, id),
            (r, p),
            (r, r),
            (r, -r),
        ] {
            let expected = G2Affine::from(G2Projective::from(a) + G2Projective::from(b));
            assert_eq!(a.add_affine(&b), expected);
            // What `add_affine` runs in the zkVM, here on the software stand-ins for the
            // precompiles, which refuse the operands the precompiles refuse.
            assert_eq!(add_on_precompiles(&a, &b), expected);
        }
    }

    /// Two `x` that agree in one coefficient are two different `x`.
    #[test]
    fn add_on_precompiles_compares_both_coefficients_of_x() {
        // the first two points with `x.c0 = 1`, and the first two with `x.c1 = 1`
        let mut one_c0 = (0u64..).filter_map(|c1| with_x(1, c1));
        let mut one_c1 = (0u64..).filter_map(|c0| with_x(c0, 1));
        for (a, b) in [
            (one_c0.next().unwrap(), one_c0.next().unwrap()),
            (one_c1.next().unwrap(), one_c1.next().unwrap()),
        ] {
            assert!(a.x != b.x && (a.x.c0 == b.x.c0 || a.x.c1 == b.x.c1));
            for (a, b) in [(a, b), (b, a), (a, -b)] {
                let expected = G2Affine::from(G2Projective::from(a) + G2Projective::from(b));
                assert_eq!(a.add_affine(&b), expected);
                assert_eq!(add_on_precompiles(&a, &b), expected);
            }
        }
    }

    /// No point of the curve has `y = 0`. A point off it that has is its own opposite, and the
    /// double precompile refuses it.
    #[test]
    fn raw_doubling_with_y_zero_is_the_identity() {
        let p = RawG2::from_affine(&G2Affine {
            x: Fp2::one(),
            y: Fp2::zero(),
            infinity: Choice::from(0),
        });
        assert_eq!(p.negated(), p);
        assert_eq!(p.twice(), RawG2::IDENTITY);
        assert_eq!(p.plus(&p), RawG2::IDENTITY);
    }

    // The stand-ins refuse what the precompiles refuse.

    #[test]
    #[should_panic(expected = "the add syscall refuses equal x")]
    fn the_add_stand_in_refuses_a_point_and_itself() {
        let p = RawG2::from_affine(&G2Affine::generator());

        p.add_distinct(&p);
    }

    #[test]
    #[should_panic(expected = "the add syscall refuses equal x")]
    fn the_add_stand_in_refuses_opposite_points() {
        let p = RawG2::from_affine(&G2Affine::generator());

        p.add_distinct(&p.negated());
    }

    #[test]
    #[should_panic(expected = "the add syscall has no point at infinity")]
    fn the_add_stand_in_refuses_the_point_at_infinity_on_the_left() {
        let p = RawG2::from_affine(&G2Affine::generator());

        RawG2::IDENTITY.add_distinct(&p);
    }

    #[test]
    #[should_panic(expected = "the add syscall has no point at infinity")]
    fn the_add_stand_in_refuses_the_point_at_infinity_on_the_right() {
        let p = RawG2::from_affine(&G2Affine::generator());

        p.add_distinct(&RawG2::IDENTITY);
    }

    #[test]
    #[should_panic(expected = "the double syscall has no point at infinity")]
    fn the_double_stand_in_refuses_the_point_at_infinity() {
        RawG2::IDENTITY.double_nonzero_y();
    }

    #[test]
    #[should_panic(expected = "the double syscall refuses y = 0")]
    fn the_double_stand_in_refuses_y_zero() {
        let p = RawG2::from_affine(&G2Affine {
            x: Fp2::one(),
            y: Fp2::zero(),
            infinity: Choice::from(0),
        });

        p.double_nonzero_y();
    }

    /// A point off the curve: the x of a point of the curve, and its y plus one.
    #[test]
    #[should_panic(expected = "two points of the curve with one x are equal or opposite")]
    fn add_on_precompiles_refuses_one_x_with_two_unrelated_ys() {
        let p = G2Affine::generator();
        let off_the_curve = G2Affine {
            x: p.x,
            y: p.y + Fp2::one(),
            infinity: Choice::from(0),
        };
        assert!(!bool::from(off_the_curve.is_on_curve()));

        add_on_precompiles(&p, &off_the_curve);
    }

    #[test]
    fn multiply_vartime_matches_constant_time() {
        let mut rng = rng();
        let points = [
            G2Projective::identity(),
            G2Projective::generator(),
            G2Projective::random(&mut rng),
        ];
        let scalars = edge_scalars()
            .into_iter()
            .chain((0..8).map(|_| Scalar::random(&mut rng)));
        for k in scalars {
            let by = k.to_bytes();
            for p in &points {
                let expected = p.multiply(&by);
                assert_eq!(p.multiply_vartime(&by), expected);
                let raw = RawG2::from_affine(&G2Affine::from(p));
                assert_eq!(multiply_windowed(raw, &by).into_projective(), expected);
            }
        }
        // a point outside G2 is in `test_clear_cofactor`
    }

    #[test]
    fn the_raw_subgroup_check_agrees() {
        let mut rng = rng();
        for _ in 0..4 {
            let p = G2Affine::from(G2Projective::random(&mut rng));
            assert!(is_torsion_free_with::<RawG2>(&p));
            assert!(is_torsion_free_with::<G2Projective>(&p));
        }
        // off the subgroup in `test_is_torsion_free` and `test_clear_cofactor`
    }

    #[test]
    fn mul_by_abs_x_multiplies_by_abs_x() {
        let mut rng = rng();
        let by = X.to_le_bytes();
        for p in [
            G2Affine::identity(),
            G2Affine::generator(),
            G2Affine::from(G2Projective::random(&mut rng)),
            outside_the_subgroup(),
        ] {
            let expected = multiply_windowed(G2Projective::from(p), &by);
            assert_eq!(mul_by_abs_x(&G2Projective::from(p)), expected);
            assert_eq!(
                mul_by_abs_x(&RawG2::from_affine(&p)).into_projective(),
                expected
            );
        }
    }

    /// `[h_2 r / 13^2] p`: the part of `p` whose order divides $13^2$, which divides $h_2$.
    fn order_dividing_169(p: &G2Affine) -> G2Affine {
        // h_2 r / 169, little-endian
        const BY: [u8; 95] = [
            0xdd, 0xcf, 0x41, 0x09, 0x38, 0xe3, 0xf4, 0x29, 0x45, 0x91, 0x81, 0x82, 0x88, 0x29,
            0x06, 0xa7, 0xf8, 0x8f, 0xfd, 0xc3, 0x33, 0x5c, 0xca, 0xb3, 0xb4, 0x50, 0xc7, 0x18,
            0x2d, 0x8f, 0x56, 0x96, 0x8e, 0xd7, 0x37, 0x77, 0x90, 0x1e, 0x46, 0xd6, 0x48, 0x5b,
            0xfc, 0xf1, 0x0f, 0xc1, 0xda, 0xcf, 0xb8, 0xed, 0x7c, 0x5f, 0xd4, 0xf5, 0x77, 0x36,
            0xd3, 0xa7, 0x57, 0x15, 0xd7, 0x07, 0x39, 0xb3, 0xca, 0x96, 0x43, 0xc8, 0xbd, 0xb9,
            0xf3, 0x56, 0x83, 0x70, 0xb6, 0xa6, 0x1f, 0x1c, 0xba, 0x28, 0xb7, 0x65, 0x0c, 0x0a,
            0x44, 0x6c, 0x13, 0xa7, 0x31, 0xa7, 0xcd, 0x49, 0x54, 0x00, 0x04,
        ];
        G2Affine::from(G2Projective::from(p).multiply_vartime(&BY))
    }

    /// Points of $\mathbb{G}_2$ and points outside it, among them points of small order and
    /// points with a part of small order, on which the precompiles meet equal and opposite
    /// operands.
    #[test]
    fn the_raw_cofactor_clearing_agrees() {
        let mut rng = rng();
        let outside: Vec<G2Affine> = (1u64..)
            .filter_map(|i| with_x(i, 0))
            .filter(|p| !bool::from(p.is_torsion_free()))
            .take(4)
            .collect();
        let small: Vec<G2Affine> = outside
            .iter()
            .map(order_dividing_169)
            .filter(|q| !bool::from(q.is_identity()))
            .collect();
        assert!(!small.is_empty());
        for q in &small {
            assert!(bool::from(
                G2Projective::from(q).multiply_vartime(&[169]).is_identity()
            ));
        }
        let g = G2Affine::from(G2Projective::random(&mut rng));
        let mut points = vec![G2Affine::identity(), G2Affine::generator(), g];
        points.extend(&outside);
        points.extend(&small);
        points.extend(
            small
                .iter()
                .map(|q| G2Affine::from(G2Projective::from(q) + g)),
        );
        for p in &points {
            let expected = G2Projective::from(p).clear_cofactor();
            assert!(bool::from(G2Affine::from(expected).is_torsion_free()));
            assert_eq!(clear_cofactor_with::<RawG2>(p).into_projective(), expected);
            assert_eq!(clear_cofactor_with::<G2Projective>(p), expected);
        }
    }

    /// What `MAP_FP2_TO_G2` clears: images of the map.
    #[cfg(feature = "experimental")]
    #[test]
    fn the_raw_cofactor_clearing_agrees_on_the_map() {
        use crate::hash_to_curve::MapToCurve;

        let mut rng = rng();
        for _ in 0..8 {
            let p = G2Affine::from(G2Projective::map_to_curve(&Fp2::random(&mut rng)));
            assert_eq!(
                clear_cofactor_with::<RawG2>(&p).into_projective(),
                G2Projective::from(p).clear_cofactor()
            );
        }
    }

    fn naive(points: &[G2Affine], scalars: &[Scalar]) -> G2Projective {
        points
            .iter()
            .zip(scalars)
            .map(|(p, s)| G2Projective::from(p).multiply(&s.to_bytes()))
            .sum()
    }

    fn inputs(n: usize, rng: &mut XorShiftRng) -> (Vec<G2Affine>, Vec<Scalar>) {
        let mut points: Vec<G2Affine> = (0..n)
            .map(|_| G2Affine::from(G2Projective::random(&mut *rng)))
            .collect();
        let mut scalars: Vec<Scalar> = (0..n).map(|_| Scalar::random(&mut *rng)).collect();
        // repeats, opposites, the identity and edge scalars
        if n >= 4 {
            points[1] = points[0];
            points[2] = -points[0];
            points[3] = G2Affine::identity();
            for (s, e) in scalars.iter_mut().zip(edge_scalars()) {
                *s = e;
            }
        }
        (points, scalars)
    }

    #[test]
    fn msm_matches_naive() {
        let mut rng = rng();
        for n in [0, 1, 2, 3, 5, 16, 40, 130] {
            let (points, scalars) = inputs(n, &mut rng);
            let expected = naive(&points, &scalars);
            assert_eq!(
                G2Projective::msm_variable_base(&points, &scalars),
                expected,
                "n {n}"
            );
            if n <= 16 {
                assert_eq!(
                    msm::<RawG2>(&points, &scalars).into_projective(),
                    expected,
                    "raw, n {n}"
                );
            }
        }
    }

    #[test]
    fn every_method_matches_naive() {
        let mut rng = rng();
        let (points, scalars) = inputs(12, &mut rng);
        let expected = naive(&points, &scalars);
        let (bases, digits) = gls_split(&points, &scalars);
        let proj: Vec<G2Projective> = bases.iter().map(G2Projective::from).collect();
        let raw: Vec<RawG2> = bases.iter().map(RawG2::from_affine).collect();
        for w in 2..=7 {
            assert_eq!(straus(&proj, &digits, w), expected, "straus {w}");
        }
        for c in 1..=16 {
            assert_eq!(pippenger(&proj, &digits, c), expected, "pippenger {c}");
        }
        for (w, c) in [(2, 1), (4, 3), (6, 8)] {
            assert_eq!(
                straus(&raw, &digits, w).into_projective(),
                expected,
                "raw straus {w}"
            );
            assert_eq!(
                pippenger(&raw, &digits, c).into_projective(),
                expected,
                "raw pippenger {c}"
            );
        }
        // the same scalar against P and -P cancels
        let p = points[0];
        assert_eq!(
            G2Projective::msm_variable_base(&[p, -p], &[scalars[4], scalars[4]]),
            G2Projective::identity()
        );
    }

    #[test]
    fn best_method_grows_with_size() {
        assert!(matches!(best_method(4), Method::Straus(_)));
        assert!(matches!(best_method(4096), Method::Pippenger(_)));
    }
}
