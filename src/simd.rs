use bytemuck::Zeroable;
use cfg_if::cfg_if;
use core::{
    fmt::Debug,
    marker::PhantomData,
    num::NonZeroUsize,
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign},
    ptr, slice,
};

use pastey::paste;

mod u8array {
    use bytemuck::Zeroable;

    pub trait U8Array: Copy + Zeroable {}
    impl<const N: usize> U8Array for [u8; N] {}
}
use u8array::U8Array;

macro_rules! wide_float_simd_field_impl {
   ( $($name:ty : $elm:ty : $lanes:expr),* ) => {
        $(paste! {
        impl SimdField for $name {
            const SF_ZERO: Self = Self::ZERO;
            const SF_ONE: Self = Self::ONE;
            const SF_EPS: Self =  Self::splat(Self::Element::EPSILON);
            const SF_LANES: NonZeroUsize = NonZeroUsize::new($lanes).unwrap();
            type Element = $elm;

            #[inline(always)]
            fn mul_add(self, m: Self, a: Self) -> Self {
               self.mul_add(m, a)
            }

            #[inline(always)]
            fn splat(v: Self::Element) -> Self {
                Self::splat(v)
            }

            #[inline(always)]
            fn as_slice(&self) -> &[$elm] {
                self.as_array()
            }

            #[inline(always)]
            fn as_mut_slice(&mut self) -> &mut [$elm] {
                self.as_mut_array()
            }

            #[inline(always)]
            fn reduce_add(self) -> Self::Element {
               self.reduce_add()
            }

            #[inline(always)]
            fn abs(self) -> Self {
                self.abs()
            }

            #[inline(always)]
            fn max(self, other: Self) -> Self {
                self.max(other)
            }

            #[inline(always)]
            fn exp(self) -> Self {
                self.exp()
            }

            #[inline(always)]
            fn ln(self) -> Self {
                self.ln()
            }

            #[inline(always)]
            fn log2(self) -> Self {
                self.log2()
            }

            #[inline(always)]
            fn exp2(self) -> Self {
                self.exp2()
            }

            #[inline(always)]
            fn recip(self) -> Self {
               Self::SF_ONE / self
            }

            #[inline(always)]
            fn round(self) -> Self {
                self.round()
            }
        }
        })*
    };
}

cfg_if! {
    if  #[cfg(target_feature="avx")] {
        pub type MaxSimdf32 = wide::f32x8;
        wide_float_simd_field_impl![
            MaxSimdf32 : f32 : 8
        ];
    } else if #[cfg(any(target_feature="sse", target_feature="simd128", all(target_feature="neon",target_arch="aarch64")))] {
        pub type MaxSimdf32 = wide::f32x4;
        wide_float_simd_field_impl![
            MaxSimdf32 : f32 : 4
        ];
    } else {
        pub type MaxSimdf32 = f32;
    }
}

cfg_if! {
    if  #[cfg(target_feature="avx512f")] {
        pub type MaxSimdf64 = wide::f64x8;
        wide_float_simd_field_impl![
            MaxSimdf64 : f64 : 8
        ];
    } else if  #[cfg(target_feature="avx")] {
        pub type MaxSimdf64 = wide::f64x4;
        wide_float_simd_field_impl![
            MaxSimdf64 : f64 : 4
        ];
    } else if #[cfg(any(target_feature="sse", target_feature="simd128", all(target_feature="neon",target_arch="aarch64")))] {
        pub type MaxSimdf64 = wide::f64x2;
        wide_float_simd_field_impl![
            MaxSimdf64 : f64 : 2
        ];
    } else {
        pub type MaxSimdf64 = f64;
    }
}

/// # Warning
///
/// Although this trait is public, it is not meant to imported or implemented as its API
/// cannot yet be considered stable.
pub trait SimdField:
    Copy
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
    + MulAssign
    + Div<Output = Self>
    + DivAssign
    + Neg<Output = Self>
    + PartialEq
    + Zeroable
{
    const SF_ZERO: Self;
    const SF_ONE: Self;
    const SF_EPS: Self;
    const SF_LANES: NonZeroUsize;
    const SF_L: usize = const { Self::SF_LANES.get() };

    type Element: SimdField;

    fn splat(v: Self::Element) -> Self;

    fn as_slice(&self) -> &[Self::Element];

    fn as_mut_slice(&mut self) -> &mut [Self::Element];

    fn mul_add(self, m: Self, a: Self) -> Self;

    fn reduce_add(self) -> Self::Element;

    fn abs(self) -> Self;

    fn max(self, other: Self) -> Self;

    fn exp(self) -> Self;

    fn ln(self) -> Self;

    fn log2(self) -> Self;

    fn exp2(self) -> Self;

    fn recip(self) -> Self;

    fn round(self) -> Self;
}

macro_rules! primitive_float_simd_field_impl {
   ( $($t:ty),* ) => {
        $(

        impl SimdField for $t {
            const SF_ZERO: Self = 0.0;
            const SF_ONE: Self = 1.0;
            const SF_EPS: Self = Self::EPSILON;
            const SF_LANES: NonZeroUsize = NonZeroUsize::new(1).unwrap();
            type Element = Self;

            #[inline(always)]
            fn mul_add(self, m: Self, a: Self) -> Self {
                self.mul_add(m, a)
            }

            #[inline(always)]
            fn splat(v: Self::Element) -> Self {
                v
            }

            #[inline(always)]
            fn as_slice(&self) -> &[Self] {
               unsafe {slice::from_raw_parts(self, 1)}
            }

            #[inline(always)]
            fn as_mut_slice(&mut self) -> &mut [Self] {
                unsafe {slice::from_raw_parts_mut(self, 1)}
            }

            #[inline(always)]
            fn reduce_add(self) -> Self::Element {
               self
            }

            #[inline(always)]
            fn abs(self) -> Self {
                self.abs()
            }

            #[inline(always)]
            fn max(self, other: Self) -> Self {
                self.max(other)
            }

            #[inline(always)]
            fn exp(self) -> Self {
                self.exp()
            }

            #[inline(always)]
            fn ln(self) -> Self {
                self.ln()
            }

            #[inline(always)]
            fn log2(self) -> Self {
                self.log2()
            }

            #[inline(always)]
            fn exp2(self) -> Self {
                self.exp2()
            }

            #[inline(always)]
            fn recip(self) -> Self {
                self.recip()
            }

            #[inline(always)]
            fn round(self) -> Self {
                self.round()
            }
        }
        )*
    };
}

primitive_float_simd_field_impl![f64, f32];

#[allow(unused)]
pub(crate) struct Proof<T>(PhantomData<T>);

/// # Warning
///
/// Although this trait is public, it is not meant to imported or implemented as its API
/// cannot yet be considered stable.
pub trait SimdAble: SimdField<Element = Self> + PartialOrd + Debug {
    type SimdT: SimdField<Element = Self>;

    /// A `u8` array type which has at least half the size of `Self``.
    type Half: U8Array;

    fn is_finite(&self) -> bool;

    fn from_usize(v: usize) -> Self;
}

macro_rules! wide_simd_able_impl {
     ( $( $elm:ty : $simdt:ty : $half_len:expr),* ) => {
        $(
        impl Proof<$elm> {
            const _HALF_VALIDATION: () = const {
                assert!((size_of::<$elm>() >> 1) == $half_len);
            };
        }

        impl SimdAble for $elm {
            type SimdT = $simdt;

            type Half = [u8; $half_len];

            #[inline(always)]
            fn is_finite(&self) -> bool {
                (*self).is_finite()
            }

            #[inline(always)]
            fn from_usize(v: usize) -> Self {
                v as _
            }
        }
        )*
    };
}

wide_simd_able_impl![
    f32 : MaxSimdf32 : 2,
    f64 : MaxSimdf64: 4
];

#[inline(always)]
pub(crate) unsafe fn _zip_compute_assign<
    const A: usize,
    const RA: usize,
    const R: usize,
    T: SimdAble,
    F: FnMut(&mut [T::SimdT; RA], &[T::SimdT; R]) -> [T::SimdT; A],
>(
    mut assigns: [&mut [T]; A],
    mut read_assigns: [&mut [T]; RA],
    reads: [&[T]; R],
    len: usize,
    mut f: F,
) {
    if len == 0 {
        return;
    }

    let mut read_assigns_simd = [<T::SimdT>::SF_ONE; RA];
    let mut reads_simd = [<T::SimdT>::SF_ONE; R];

    let mut offset = 0;
    while offset < len {
        let chunk_size = (len - offset).min(T::SimdT::SF_LANES.get());
        unsafe {
            for (dim, read_assign) in read_assigns.iter().enumerate() {
                ptr::copy_nonoverlapping::<T>(
                    read_assign.get_unchecked(offset) as *const T,
                    read_assigns_simd
                        .get_unchecked_mut(dim)
                        .as_mut_slice()
                        .as_mut_ptr(),
                    chunk_size,
                );
            }

            for (dim, read) in reads.iter().enumerate() {
                ptr::copy_nonoverlapping::<T>(
                    read.get_unchecked(offset) as *const T,
                    reads_simd
                        .get_unchecked_mut(dim)
                        .as_mut_slice()
                        .as_mut_ptr(),
                    chunk_size,
                );
            }

            let assigns_simd = f(&mut read_assigns_simd, &reads_simd);

            for (dim, assign) in assigns.iter_mut().enumerate() {
                ptr::copy_nonoverlapping::<T>(
                    assigns_simd.get_unchecked(dim).as_slice().as_ptr(),
                    assign.get_unchecked_mut(offset) as *mut T,
                    chunk_size,
                );
            }

            for (dim, read_assign) in read_assigns.iter_mut().enumerate() {
                ptr::copy_nonoverlapping::<T>(
                    read_assigns_simd.get_unchecked(dim).as_slice().as_ptr(),
                    read_assign.get_unchecked_mut(offset) as *mut T,
                    chunk_size,
                );
            }
        }

        offset += T::SimdT::SF_LANES.get();
    }
}
