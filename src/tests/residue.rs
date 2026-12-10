//! The witness of the final exponentiation that the zkVM checks in place of computing it.
//!
//! The host's side is pico's hook on fd 18 (`FD_BLS12_381_FINAL_EXP`). `reference_witness` here
//! finds the witness as that hook does, so that these tests reach the guest's check with a witness
//! for any product of pairings. The integers are computed with `num-bigint`.

use crate::fp::Fp;
use crate::fp12::Fp12;
use crate::fp6::Fp6;
use crate::pairings::residue_witness_in;
#[cfg(feature = "alloc")]
use crate::{multi_miller_loop, G1Affine, G1Projective, G2Affine, G2Prepared, G2Projective};
use crate::{MillerLoopResult, Scalar, BLS_X};
#[cfg(feature = "alloc")]
use ff::Field;
#[cfg(feature = "alloc")]
use group::Group;
use num_bigint::BigUint;
use rand_core::SeedableRng;
use rand_xorshift::XorShiftRng;
use std::panic::catch_unwind;
use std::vec::Vec;

type KnownAnswer = (&'static [(usize, u64)], [&'static str; 12]);

/// What pico's hook answers for two elements whose final exponentiation is the identity, `g^r`
/// for a `g` with a few small coefficients: `(g, c)`, `g` as the positions of its coefficients
/// that are not 0 in the layout of [`Fp12::to_bytes`] and their values, `c` as its twelve
/// coefficients. The part of order 27 of the first `g^r` has order 27, and that of the second
/// is 1. pico's hook tests hold the same two, so a change on either side to the layout, to
/// `lambda`, or to which `c` the host picks fails one of the two. Computed in plain integers,
/// apart from both.
const KNOWN_ANSWERS: [KnownAnswer; 2] = [
    (
        &[(0, 3), (1, 1), (6, 5)],
        [
            "0a06d5afbd5bdcc6722dbd42bc299b0d699c559bafe34d6b679cdcb8638dfdb02d6c942ad8e8414eb0331d3882ccae76",
            "0e82552f554d8fd734a8a0d96a85f6c832874f30233b4a37cd6efd4a71804103fdcb52362881b0c32102c8d4c402c643",
            "0171b38c69860460486d8c30c9a77fbb3610fdef4e345cf71c3abae6772ebba6998042bdb478001ae8207d5eb70d9736",
            "0ef144d304c13bba8ee951f59121d2864584cf2ac56c9ceb9db621ee5598a1ba055e0e171d835324124b224105345baf",
            "0c3aaf99bcf81043f5fee344243c779dc5d76ad223327b05788685a660af6702b2d6d7ca38e367da5df94356859c4cbb",
            "0842696b072b791089949d486f3e836488f1bab3369f1535e00eaa9920c6a80cc8efaa7da3f6f0a15658b5910657017a",
            "012e71c580d16d87a4f5272c253f84be647fd3d8f95bffece1401859eedbef0330b17136ba8bf9a4eccc820caf9af6bb",
            "054097f82ad427393f9ba0a442e7640219e9151df64359ae374357e62adc88a25084f974e34aa7b32254b3131ee66b16",
            "0806bd1d817ce1f00a77cf8924a3d7ab09e7f831e95f11209b5b6b2e3d58ac328bdc72c9bd7f9a5da7458d4afb4a5091",
            "1283a41c0810ab99bd86f71025cf459bc00939fa8f2820f0ff133dc3ff69d5df48359b80313bf71352f5e07585100ff9",
            "08193e5d7c9784d51281b391abc0c7b713ccf401c270f6cced1036f9b3c91fa13c31f666cba1210e41a1d323be39d1af",
            "0da65e38b9beea25e991402e0a4945d8448f6cf9c0bc7e46cbc6b16b1fc51b43e67e0288315a30cdb82f2483836fffb4",
        ],
    ),
    (
        &[(0, 1), (6, 1)],
        [
            "0802d34294903d5b7ea5d964cc9c2fa830db3e7a5c455bea71dfd00650830466930f6ddf5de1dc749d29627780e0144e",
            "1427cba8cd1fb8459096c94bf8311ff282c923c4022e58915a6fa2d8de4dcf645001752100fa98957918bd5f4d85266b",
            "076440743e37e30a42aacab2affcb52bdcc0a50512fbf14ccd4346b7e14a3ea52906e166db5c7d3cbf51875c70dc5b2f",
            "083b08d29931585f01007e1325d5b08312bec7da059bdb89133f8ecb2e3c40b8c42fff12dab88a64019935fda0e03797",
            "0ab78d10d22a2cb6a0ddbae2590be26f9b75982d0cdb0de4991d6e3fb48292fe7fcac67d18dba486569760ed8e5bd751",
            "09130ca179762c719ed3fdb68e62495fb697120ab0c750eaa1e8bab217088fa5e1100ac1514460fcd471ab1fa3e5f275",
            "04406c2f9c07f605be3e172770280fb2043c9dcd46519b6ff26a32f33cd20b8e44562ae955c2febc6bb7d8ace78a054d",
            "190614bf79e16e5e18a3f6dae366f842f8d54900dd1087b916bcd89e40f7246711e68b8f42c34232b0d2ee84765ea8c6",
            "09d42f8b9559fc992af0d9d110477748281ea0c4142264d6ce9cd57a3b02e208a0c3c2db51f89c855766648c7d75d864",
            "131027bd081c25676b0d2e33b072935735dcde75dbf826ea9b71ea7a835b05384e7bc9e97db9f5d2ab4306b70370a093",
            "141f2b25ebf4f35ccee0c3472a1b1d0060b6f750a2353e88633ecb9199b311fcd574cb5979201dc9cf030bb6926ffc45",
            "0f272a13e208856599e8e7c66cb9a4e57a396479212fae9415fd716e37acbad59867e82de2abd986910c717a01c5d639",
        ],
    ),
];

/// `q`, `r`, `h = (q^12 - 1) / r`, `lambda = q - x = q + |x|`, and the host's exponent: `1 /
/// lambda` modulo `(q^6 + 1) / r`.
struct Integers {
    q: BigUint,
    r: BigUint,
    h: BigUint,
    lambda: BigUint,
    lambda_root_in_u: BigUint,
}

fn integers() -> Integers {
    let abs_x = BigUint::from(BLS_X);
    // q = (x - 1)^2 (x^4 - x^2 + 1) / 3 + x and r = x^4 - x^2 + 1, for x = -|x|.
    let r = abs_x.pow(4) - abs_x.pow(2) + 1u8;
    let q = (&abs_x + 1u8).pow(2) * &r / 3u8 - &abs_x;
    let lambda = &q + &abs_x;
    let order_of_u = (q.pow(6) + 1u8) / &r;
    Integers {
        h: (q.pow(12) - 1u8) / &r,
        lambda_root_in_u: lambda.modinv(&order_of_u).expect("prime to lambda"),
        q,
        r,
        lambda,
    }
}

fn gcd(a: &BigUint, b: &BigUint) -> BigUint {
    let (mut a, mut b) = (a.clone(), b.clone());
    while b != BigUint::from(0u8) {
        let rest = &a % &b;
        a = b;
        b = rest;
    }
    a
}

fn pow(f: &Fp12, e: &BigUint) -> Fp12 {
    let mut res = Fp12::one();
    for i in (0..e.bits()).rev() {
        res = res.square();
        if e.bit(i) {
            res *= f;
        }
    }
    res
}

fn w() -> Fp12 {
    Fp12 {
        c0: Fp6::zero(),
        c1: Fp6::one(),
    }
}

/// The witness pico's hook gives: `u = f^(q^6 - 1) = conj(f) / f`, its `lambda`-th root `u^e`,
/// and `c = 1 + conj(u^e)`, or `w` when `u^e = -1`; `None` when that `c` fails the guest's check.
fn reference_witness(f: &Fp12, integers: &Integers) -> Option<Fp12> {
    let f_inverse = Option::<Fp12>::from(f.invert())?;
    let root = pow(&(f.conjugate() * f_inverse), &integers.lambda_root_in_u);
    let c = if root == -Fp12::one() {
        w()
    } else {
        root.conjugate() + Fp12::one()
    };
    MillerLoopResult(*f).has_residue_witness(&c).then_some(c)
}

/// The host's answer that gives `c`.
fn answer(c: &Fp12) -> Vec<u8> {
    [&[1u8][..], &c.to_bytes()[..]].concat()
}

fn unhex(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

fn be(x: &BigUint, len: usize) -> Vec<u8> {
    let mut bytes = x.to_bytes_le();
    bytes.resize(len, 0);
    bytes.reverse();
    bytes
}

/// An element from the positions of its coefficients that are not 0, in the layout of
/// [`Fp12::to_bytes`], and their values.
fn element(coefficients: &[(usize, u64)]) -> Fp12 {
    let mut bytes = [0u8; 576];
    for &(position, value) in coefficients {
        bytes[48 * position + 40..48 * (position + 1)].copy_from_slice(&value.to_be_bytes());
    }
    Fp12::from_bytes(&bytes).unwrap()
}

fn rng() -> XorShiftRng {
    XorShiftRng::from_seed([
        0x59, 0x62, 0xbe, 0x5d, 0x76, 0x3d, 0x31, 0x8d, 0x17, 0xdb, 0x37, 0x32, 0x54, 0x06, 0xbc,
        0xe5,
    ])
}

/// The facts the soundness of the check and the need for `s` rest on.
#[test]
fn the_integers() {
    let n = integers();
    // q and r are the crate's moduli.
    assert_eq!((-Fp::one()).to_bytes().to_vec(), be(&(&n.q - 1u8), 48));
    let mut r_minus_1 = (-Scalar::one()).to_bytes().to_vec();
    r_minus_1.reverse();
    assert_eq!(r_minus_1, be(&(&n.r - 1u8), 32));
    // lambda = 3 p^2 r, for p = (1 - x) / 3.
    let p = (BigUint::from(BLS_X) + 1u8) / 3u8;
    assert_eq!(n.lambda, 3u8 * &p * &p * &n.r);
    // h = 27 p l with l prime to 3p, so gcd(lambda, h) = 3p: the lambda-th powers miss a part of
    // order 3p of the elements with f^h = 1.
    let l = &n.h / (27u8 * &p);
    assert_eq!(&l * 27u8 * &p, n.h);
    assert_eq!(gcd(&l, &(3u8 * &p)), BigUint::from(1u8));
    assert_eq!(gcd(&n.lambda, &n.h), 3u8 * &p);
    // q^6 - 1 divides h: every s in Fp6* has s^h = 1. It holds the part of order 3p.
    assert_eq!(&n.h % (n.q.pow(6) - 1u8), BigUint::from(0u8));
    assert_eq!((n.q.pow(6) - 1u8) % (27u8 * &p), BigUint::from(0u8));
}

/// `final_exponentiation` raises to `3h`, and 3 is prime to `r`.
#[test]
fn the_final_exponentiation_raises_to_3h() {
    let n = integers();
    assert_ne!(&n.r % 3u8, BigUint::from(0u8));
    let three_h = 3u8 * &n.h;
    let mut rng = rng();
    for _ in 0..2 {
        let f = Fp12::random(&mut rng);
        assert_eq!(
            MillerLoopResult(f).final_exponentiation().0,
            pow(&f, &three_h)
        );
    }
}

/// pico's known answers pass the guest's check, and are what `reference_witness` finds; so are
/// the witnesses of 1 and of `w`, where `u^e = -1`.
#[test]
fn the_known_answers_pass_the_guests_check() {
    let n = integers();
    for (g, c) in KNOWN_ANSWERS {
        let f = MillerLoopResult(pow(&element(g), &n.r));
        let answer = [&[1u8][..], &unhex(&c.concat())].concat();
        let c = residue_witness_in(&answer).unwrap().unwrap();
        assert!(f.has_residue_witness(&c));
        assert_eq!(reference_witness(&f.0, &n), Some(c));
        assert!(f.final_exponentiation_is_identity_given(&answer));
    }
    assert_eq!(reference_witness(&w(), &n), Some(w()));
    assert_eq!(
        reference_witness(&Fp12::one(), &n),
        Some(Fp12::one() + Fp12::one())
    );
}

/// Every coefficient of the witness counts, and neither the witness nor the element may be 0.
#[test]
fn the_check_takes_every_coefficient_of_the_witness() {
    let n = integers();
    let (g, c) = KNOWN_ANSWERS[0];
    let f = MillerLoopResult(pow(&element(g), &n.r));
    let answer = [&[1u8][..], &unhex(&c.concat())].concat();
    for k in 0..12 {
        let mut changed = answer.clone();
        changed[1 + 48 * k + 47] ^= 1;
        let c = residue_witness_in(&changed).unwrap().unwrap();
        assert!(!f.has_residue_witness(&c), "coefficient {k}");
    }
    assert!(!f.has_residue_witness(&Fp12::zero()));
    assert!(!MillerLoopResult(Fp12::zero()).has_residue_witness(&Fp12::one()));
}

/// In the zkVM the answer is taken as it comes: a witness that holds settles it, no witness
/// computes the final exponentiation, and anything else panics.
#[test]
fn the_zkvm_path() {
    let n = integers();
    let mut rng = rng();
    let g = Fp12::random(&mut rng);
    let f = MillerLoopResult(pow(&g, &n.r));
    let c = reference_witness(&f.0, &n).unwrap();
    assert!(f.final_exponentiation_is_identity_given(&answer(&c)));
    assert!(f.final_exponentiation_is_identity_given(&[0]));
    assert!(!MillerLoopResult(g).final_exponentiation_is_identity_given(&[0]));
    assert_eq!(reference_witness(&g, &n), None);

    let wrong = answer(&(c + Fp12::one()));
    assert!(catch_unwind(|| f.final_exponentiation_is_identity_given(&wrong)).is_err());
    let mut not_canonical = answer(&c);
    not_canonical[1..49].copy_from_slice(&be(&n.q, 48));
    let short = answer(&c)[..576].to_vec();
    let malformed: [&[u8]; 6] = [&[], &[2], &[0, 0], &[1], &short, &not_canonical];
    for answer in malformed {
        assert_eq!(residue_witness_in(answer), Err(()));
        assert!(catch_unwind(|| f.final_exponentiation_is_identity_given(answer)).is_err());
    }
}

/// Products of pairings that hold and that do not: the zkVM's path and the computed one agree
/// with the final exponentiation, including when there are no pairs or a pair has the identity.
#[cfg(feature = "alloc")]
#[test]
fn products_of_pairings_agree_with_the_final_exponentiation() {
    let n = integers();
    let mut rng = rng();
    let h = G2Prepared::from(G2Affine::generator());
    for _ in 0..3 {
        let (a, b) = (Scalar::random(&mut rng), Scalar::random(&mut rng));
        let p = G1Affine::from(G1Projective::generator() * a);
        let q = G2Prepared::from(G2Affine::from(G2Projective::generator() * b));
        let ab = G1Affine::from(-(G1Projective::generator() * (a * b)));
        let ab_1 = G1Affine::from(-(G1Projective::generator() * (a * b + Scalar::one())));
        for (terms, holds) in [
            ([(&p, &q), (&ab, &h)], true),
            ([(&p, &q), (&ab_1, &h)], false),
        ] {
            let f = multi_miller_loop(&terms);
            assert_eq!(bool::from(f.final_exponentiation().is_identity()), holds);
            assert_eq!(f.final_exponentiation_is_identity(), holds);
            match reference_witness(&f.0, &n) {
                Some(c) => {
                    assert!(holds);
                    assert!(f.final_exponentiation_is_identity_given(&answer(&c)));
                }
                None => {
                    assert!(!holds);
                    assert!(!f.final_exponentiation_is_identity_given(&[0]));
                }
            }
        }
    }
    let identity = G1Affine::identity();
    for f in [
        multi_miller_loop(&[]),
        multi_miller_loop(&[(&identity, &h)]),
    ] {
        assert_eq!(f.0, Fp12::one());
        assert!(f.final_exponentiation_is_identity());
        let c = reference_witness(&f.0, &n).unwrap();
        assert!(f.final_exponentiation_is_identity_given(&answer(&c)));
    }
}
