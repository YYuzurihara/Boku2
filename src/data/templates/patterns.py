"""Parameterized algorithms for the four difficulty levels."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Pattern:
    level: int
    name: str
    # Each (binding, Rust type, input distribution) can be permuted independently
    # of the semantics. Substitutions also vary identifiers, integer types and constants.
    args: tuple
    result: str
    spec: str
    plan: str
    body: str
    generics: str = ""


NUM = ("a", "$ty", "int")
OTHER = ("b", "$ty", "int")
SLICE = ("a", "&[$ty]", "slice")
TEXT = ("a", "&str", "text")
PATTERNS = (
    Pattern(1, "saturating_affine", (NUM, OTHER), "$ty",
            "the saturating product of `$a` and $k, followed by saturating addition of `$b`",
            "Saturate each arithmetic operation separately.",
            "$a.saturating_mul($k).saturating_add($b)"),
    Pattern(1, "bit_rotate", (NUM,), "$ty", "the bits of `$a` rotated left by $k positions",
            "Use the integer type's width-aware rotation.", "$a.rotate_left($k)"),
    Pattern(1, "subtract_pair", (("a", "($ty, $ty)", "pair"),), "$ty",
            "the second component of `$a` subtracted from the first, saturating on overflow",
            "Read the fields in order and use saturating subtraction.",
            "$a.0.saturating_sub($a.1)"),
    Pattern(1, "sign_class", (NUM,), "i8",
            "-1, 0 or 1 according as `$a` is below, equal to or above $k",
            "Match the three possible comparison results.",
            "match $a.cmp(&$k) { std::cmp::Ordering::Less => -1, std::cmp::Ordering::Equal => 0, _ => 1 }"),
    Pattern(1, "count_below", (SLICE, OTHER), "usize", "the number of elements of `$a` strictly below `$b`",
            "Count only elements satisfying the strict inequality.",
            "$a.iter().filter(|&&v| v < $b).count()"),
    Pattern(1, "reverse_prefix", (SLICE, ("b", "usize", "index")), "Vec<$ty>",
            "a copy of `$a` with its first min(`$b`, length) elements reversed",
            "Copy the slice, cap the prefix length, and reverse just that prefix.",
            "let mut out = $a.to_vec();\nlet n = $b.min(out.len());\nout[..n].reverse();\nout"),
    Pattern(2, "largest_multiple", (SLICE,), "Option<$ty>",
            "the largest multiple of $k in `$a`, or None when there is none",
            "Filter by a zero remainder and take the optional maximum.",
            "$a.iter().copied().filter(|v| v % $k == 0).max()"),
    Pattern(2, "second_word", (TEXT, ("b", "usize", "index")), "Option<&str>",
            "word number `$b` (zero based) borrowed from `$a`, splitting on Unicode whitespace",
            "Split without allocation and take the requested word.", "$a.split_whitespace().nth($b)"),
    Pattern(2, "checked_option", (("a", "Option<$ty>", "option"),), "Result<$ty, &'static str>",
            "the value in `$a` plus $k, or Err(\"missing or overflow\") for None or overflow",
            "Chain checked addition and turn the absent result into an error.",
            '$a.and_then(|n| n.checked_add($k)).ok_or("missing or overflow")'),
    Pattern(2, "take_while", (SLICE, OTHER), "Vec<$ty>",
            "the longest prefix of `$a` containing only elements different from `$b`",
            "Stop at the first equal value and collect copies of the prefix.",
            "$a.iter().copied().take_while(|&n| n != $b).collect()"),
    Pattern(2, "char_at", (TEXT, ("b", "usize", "index")), "Option<char>",
            "Unicode scalar number `$b` (zero based) of `$a`, or None if out of range",
            "Index the character iterator so that multibyte scalars remain intact.",
            "$a.chars().nth($b)"),
    Pattern(3, "lower_bound", (("a", "&[$ty]", "sorted"), OTHER), "usize",
            "the first index in sorted `$a` whose value is at least `$b`, or the length",
            "Binary search the half-open range, keeping the first possible matching index.",
            """let (mut lo, mut hi) = (0, $a.len());
while lo < hi {
    let mid = lo + (hi - lo) / 2;
    if $a[mid] < $b { lo = mid + 1; } else { hi = mid; }
}
lo"""),
    Pattern(3, "independent_sum", (("a", "&[i32]", "small_slice"),), "i64",
            "the largest sum of nonadjacent entries of `$a` (length at most 1000), allowing the empty set",
            "Track the best sums ending before each of the last two positions.",
            """let (mut older, mut best) = (0i64, 0i64);
for &v in $a { (older, best) = (best, best.max(older + i64::from(v))); }
best"""),
    Pattern(3, "parentheses", (TEXT,), "bool",
            "whether parentheses in `$a` balance, ignoring all other characters",
            "Track open parentheses and reject any unmatched closing parenthesis.",
            """let mut depth = 0usize;
for c in $a.chars() {
    match c { '(' => depth += 1, ')' if depth == 0 => return false, ')' => depth -= 1, _ => () }
}
depth == 0"""),
    Pattern(3, "graph_distance", (("a", "&[Vec<usize>]", "graph"), ("b", "usize", "index")),
            "Option<usize>", "the shortest directed path length from vertex 0 to `$b` in adjacency list `$a`, ignoring invalid neighbors; return None if absent",
            "Use a FIFO queue and visit each valid vertex once in order of distance.",
            """if $b >= $a.len() { return None; }
let mut seen = vec![false; $a.len()];
seen[0] = true;
let mut q = std::collections::VecDeque::from([(0usize, 0usize)]);
while let Some((v, d)) = q.pop_front() {
    if v == $b { return Some(d); }
    for &u in &$a[v] {
        if u < seen.len() && !seen[u] { seen[u] = true; q.push_back((u, d + 1)); }
    }
}
None"""),
    Pattern(3, "decimal_parser", (TEXT,), "Option<u32>",
            "the unsigned decimal value of `$a`; require a nonempty string of ASCII digits and a result fitting u32",
            "Reject empty or non-digit input and use checked arithmetic for each digit.",
            """if $a.is_empty() { return None; }
let mut n = 0u32;
for c in $a.bytes() {
    if !c.is_ascii_digit() { return None; }
    n = n.checked_mul(10)?.checked_add(u32::from(c - b'0'))?;
}
Some(n)"""),
    Pattern(4, "generic_min", (("a", "&[T]", "generic_slice"),), "Option<T>",
            "an owned minimum element of `$a`, or None if empty",
            "Find the smallest reference and clone only the winning element.",
            "$a.iter().min().cloned()", "<T: Ord + Clone>"),
    Pattern(4, "iterator_last", (("a", "I", "iterator"),), "Option<I::Item>",
            "the last item of the supplied iterator `$a`, or None if empty",
            "Consume the iterator and take its last item.", "$a.last()", "<I: Iterator>"),
)
