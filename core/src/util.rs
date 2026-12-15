//! General utility functions

use core::cmp::Ordering;
use core::marker::PhantomData;
use core::mem::{align_of, size_of};
use core::ops::{Deref, DerefMut};
use core::{fmt, slice};

/// Retries the condition n times and returns if it was successfull.
/// This pauses the CPU between retries if possible.
pub fn spin_wait(n: usize, mut cond: impl FnMut() -> bool) -> bool {
    for _ in 0..n {
        if cond() {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

/// Align v up to next `align`
#[inline(always)]
pub const fn align_up(v: usize, align: usize) -> usize {
    v.next_multiple_of(align)
}

/// Align v down to previous `align` (power of two!)
#[inline(always)]
pub const fn align_down(v: usize, align: usize) -> usize {
    (v / align) * align
}

/// Cache alignment for T
#[derive(Clone, Default, Hash, PartialEq, Eq)]
#[repr(align(64))]
pub struct Align<T = ()>(pub T);

const _: () = assert!(align_of::<Align>() == 64);
const _: () = assert!(align_of::<Align<usize>>() == 64);
const _: () = assert!(size_of::<Align<usize>>() == 64);

impl<T> Deref for Align<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}
impl<T> DerefMut for Align<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}
impl<T: fmt::Debug> fmt::Debug for Align<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.0, f)
    }
}

/// A slice of T stored at an offset in a byte buffer.
#[derive(Debug, Clone, Copy)]
pub struct OffsetSlice<T> {
    offset: usize,
    length: usize,
    _p: PhantomData<T>,
}
impl<T> OffsetSlice<T> {
    pub fn new(offset: usize, length: usize) -> Self {
        Self {
            offset,
            length,
            _p: PhantomData,
        }
    }
    pub fn len(&self) -> usize {
        self.length
    }
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
    pub fn as_slice<'a>(&self, buffer: &'a [u8]) -> &'a [T] {
        assert!(self.offset + self.length * size_of::<T>() <= buffer.len());
        unsafe { slice::from_raw_parts(buffer.as_ptr().add(self.offset).cast(), self.length) }
    }
    pub fn as_slice_mut<'a>(&self, buffer: &'a mut [u8]) -> &'a mut [T] {
        assert!(self.offset + self.length * size_of::<T>() <= buffer.len());
        unsafe {
            slice::from_raw_parts_mut(buffer.as_mut_ptr().add(self.offset).cast(), self.length)
        }
    }
}

/// A buffer that keeps its elements sorted.
pub struct SortedBuffer<const N: usize, T: Ord> {
    buffer: [Option<T>; N],
}
impl<const N: usize, T: Ord> SortedBuffer<N, T> {
    #[allow(clippy::new_without_default)]
    pub const fn new() -> Self {
        Self {
            buffer: [const { None }; N],
        }
    }
    /// Adds a value to the buffer, keeping it sorted (ascending) and
    /// keeping the `N` largest values. Answers whether a value was
    /// dropped: the new one, or the smallest one it pushed out.
    pub fn add(&mut self, value: T) -> bool {
        let len = self.buffer.iter().position(|e| e.is_none()).unwrap_or(N);
        // Number of kept values smaller than `value`.
        let below = self.buffer[..len]
            .iter()
            .take_while(|e| e.as_ref().is_some_and(|v| v < &value))
            .count();
        if len < N {
            self.buffer[below..=len].rotate_right(1);
            self.buffer[below] = Some(value);
            false
        } else if below == 0 {
            true // smaller than all N kept values
        } else {
            // Push out the smallest, then put `value` in place.
            self.buffer[..below].rotate_left(1);
            self.buffer[below - 1] = Some(value);
            true
        }
    }
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &T> {
        self.buffer.iter().flatten()
    }
}

/// A wrapper that sorts by the first element.
pub struct OrdBy<K: Ord, V>(pub K, pub V);
impl<K: Ord, V> Ord for OrdBy<K, V> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.cmp(&other.0)
    }
}
impl<K: Ord, V> PartialOrd for OrdBy<K, V> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<K: Ord, V> PartialEq for OrdBy<K, V> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl<K: Ord, V> Eq for OrdBy<K, V> {}

#[cfg(any(test, feature = "std"))]
pub fn logging() {
    use core::mem::transmute;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::boxed::Box;
    use std::io::Write;
    use std::thread::ThreadId;

    static MAX_LOC_WIDTH: AtomicUsize = AtomicUsize::new(0);

    struct Padding(usize);
    impl fmt::Display for Padding {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "{:width$}", "", width = self.0)
        }
    }

    let _ = env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format(move |buf, record| {
            let is_styled = buf
                .default_level_style(record.level())
                .get_fg_color()
                .is_some();

            const DIM: &str = "\x1b[90m";
            const RST: &str = "\x1b[0m";
            let reset = if is_styled { RST } else { "" };
            let color = if is_styled {
                match record.level() {
                    log::Level::Error => "\x1b[91m",
                    log::Level::Warn => "\x1b[93m",
                    log::Level::Info => "",
                    log::Level::Debug => DIM,
                    log::Level::Trace => DIM,
                }
            } else {
                ""
            };
            let prefix = if is_styled { DIM } else { "" };

            let loc = format_args!(
                "{}:{:<4}",
                record.file().unwrap_or_default(),
                record.line().unwrap_or_default()
            );
            let loc_len = record.file().map_or(0, str::len) + 1 + 4;
            let max = MAX_LOC_WIDTH.fetch_max(loc_len, Ordering::Relaxed);
            let padding = Padding(max.max(loc_len) - loc_len);

            let tid = unsafe { transmute::<ThreadId, u64>(std::thread::current().id()) };
            writeln!(
                buf,
                "{color}{:<5}{reset}{prefix} {tid:02?} {loc}{padding} >{reset}{color} {}{reset}",
                record.level(),
                record.args()
            )
        })
        .try_init();

    std::panic::set_hook(Box::new(panic_handler));
}

#[cfg(any(test, feature = "std"))]
fn panic_handler(info: &std::panic::PanicHookInfo) {
    use std::backtrace::Backtrace;
    log::error!("{info}\n{}", Backtrace::capture());
}

#[cfg(any(test, feature = "std"))]
/// Executed `f` in parallel for each element in `iter`.
pub fn parallel<I, T, F>(iter: I, f: F) -> std::vec::Vec<T>
where
    I: IntoIterator,
    I::Item: Send,
    T: Send,
    F: FnOnce(I::Item) -> T + Clone + Send,
{
    std::thread::scope(|scope| {
        let handles = iter
            .into_iter()
            .map(|t| {
                let f = f.clone();
                scope.spawn(move || f(t))
            })
            .collect::<std::vec::Vec<_>>();
        handles.into_iter().map(|t| t.join().unwrap()).collect()
    })
}

/// Simple bare bones random number generator based on wyhash.
///
/// - See <https://github.com/wangyi-fudan/wyhash>
#[cfg(any(test, feature = "std"))]
pub struct WyRand {
    pub seed: u64,
}

#[cfg(any(test, feature = "std"))]
impl WyRand {
    pub fn new(seed: u64) -> Self {
        Self { seed }
    }
    pub fn generate(&mut self) -> u64 {
        self.seed = self.seed.wrapping_add(0xa076_1d64_78bd_642f);
        let t: u128 = (self.seed as u128).wrapping_mul((self.seed ^ 0xe703_7ed1_a0b4_28db) as u128);
        (t.wrapping_shr(64) ^ t) as u64
    }
    pub fn range(&mut self, range: core::ops::Range<u64>) -> u64 {
        let mut val = self.generate();
        if range.start < range.end {
            val %= range.end - range.start;
            val + range.start
        } else {
            0
        }
    }
    pub fn shuffle<T>(&mut self, target: &mut [T]) {
        if !target.is_empty() {
            for i in 0..target.len() - 1 {
                target.swap(i, self.range(i as u64..target.len() as u64) as usize);
            }
        }
    }
}

#[cfg(any(test, feature = "std"))]
pub fn aligned_buf(size: usize) -> &'static mut [u8] {
    use std::alloc::{Layout, alloc_zeroed};
    let ptr = unsafe { alloc_zeroed(Layout::from_size_align(size, align_of::<Align>()).unwrap()) };
    unsafe { std::slice::from_raw_parts_mut(ptr, size) }
}

#[cfg(test)]
mod test {
    use super::{WyRand, align_down, align_up};

    #[test]
    fn wy_rand() {
        let mut rng = WyRand::new(0);
        let mut buckets = [0usize; 512];
        for _ in 0..512 * buckets.len() {
            buckets[rng.range(0..buckets.len() as _) as usize] += 1;
        }
        let mut min = usize::MAX;
        let mut max = 0;
        let mut avg = 0.0;
        let mut std = 0.0;
        for v in buckets {
            min = min.min(v);
            max = max.max(v);
            avg += v as f64;
            std += (v * v) as f64;
        }
        avg /= buckets.len() as f64;
        std /= buckets.len() as f64;
        std = (std - (avg * avg)).sqrt();
        println!("avg={avg:.2}, std={std:.2}, min={min}, max={max}");
    }

    #[test]
    fn align() {
        assert_eq!(align_down(0, 64), 0);
        assert_eq!(align_down(1, 64), 0);
        assert_eq!(align_down(63, 64), 0);
        assert_eq!(align_down(64, 64), 64);
        assert_eq!(align_down(65, 64), 64);

        assert_eq!(align_up(0, 64), 0);
        assert_eq!(align_up(1, 64), 64);
        assert_eq!(align_up(63, 64), 64);
        assert_eq!(align_up(64, 64), 64);
        assert_eq!(align_up(65, 64), 128);
    }

    #[test]
    fn aligned_buf() {
        use super::aligned_buf;
        let sizes = [0, 1, 63, 64, 65, 128, 256, 1024];
        for &size in &sizes {
            let buf = aligned_buf(size);
            assert_eq!(buf.len(), size, "buffer length mismatch for size {size}");
            assert!(
                (buf.as_ptr() as usize).is_multiple_of(64),
                "buffer not 64-byte aligned for size {size}"
            );
            assert!(
                buf.iter().all(|&b| b == 0),
                "buffer not zeroed for size {size}"
            );
        }
    }
}

#[cfg(test)]
mod sorted_buffer_test {
    use super::SortedBuffer;

    fn kept<const N: usize>(values: &[u32]) -> (std::vec::Vec<u32>, bool) {
        let mut b = SortedBuffer::<N, u32>::new();
        let mut dropped = false;
        for &v in values {
            dropped |= b.add(v);
        }
        (b.iter().copied().collect(), dropped)
    }

    #[test]
    fn keeps_the_largest_values_sorted() {
        assert_eq!(kept::<3>(&[5, 1, 9, 7, 2, 8]), (std::vec![7, 8, 9], true));
        assert_eq!(kept::<3>(&[9, 8, 7, 6]), (std::vec![7, 8, 9], true));
        assert_eq!(kept::<3>(&[1, 2, 3, 4]), (std::vec![2, 3, 4], true));
        assert_eq!(kept::<4>(&[3, 1, 2]), (std::vec![1, 2, 3], false));
        assert_eq!(kept::<2>(&[4, 4, 4]), (std::vec![4, 4], true));
    }
}
