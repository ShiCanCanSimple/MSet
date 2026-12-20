#include <gmpxx.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

// Guard against accidentally asking for an output that can never fit in
// memory (for example MSS<100> with one-bit inputs).
constexpr std::size_t kMaxSequenceBits = 64u * 1024u * 1024u;

struct BinaryExpansion {
    std::string prefix;  // A in .A^B, possibly empty
    std::string period;  // B in .A^B, empty for a finite expansion
};

struct Fraction {
    mpz_class num;
    mpz_class den;
};

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

bool is_bit_string(const std::string& text) {
    return std::all_of(text.begin(), text.end(), [](char ch) {
        return ch == '0' || ch == '1';
    });
}

bool is_decimal_digit(char ch) {
    return ch >= '0' && ch <= '9';
}

std::string ascii_upper(std::string text) {
    for (char& ch : text) {
        ch = static_cast<char>(
            std::toupper(static_cast<unsigned char>(ch)));
    }
    return text;
}

mpz_class parse_decimal(const std::string& text, const std::string& what) {
    if (text.empty()) {
        fail(what + "不能为空");
    }
    std::size_t start = 0;
    if (text.front() == '+') {
        start = 1;
    }
    if (start == text.size()) {
        fail(what + "必须是十进制整数");
    }
    for (std::size_t i = start; i < text.size(); ++i) {
        if (!is_decimal_digit(text[i])) {
            fail(what + "必须是十进制整数，不能包含符号或其它字符");
        }
    }
    mpz_class value;
    if (mpz_set_str(value.get_mpz_t(), text.c_str() + start, 10) != 0) {
        fail("无法解析" + what);
    }
    return value;
}

mpz_class parse_positive_integer(const std::string& text,
                                 const std::string& what) {
    const mpz_class value = parse_decimal(text, what);
    if (value < 1) {
        fail(what + "必须是正整数");
    }
    return value;
}

// Accepts .A, .A^B, .^B and the dot-less ^B form.  The dot is optional only
// for a purely periodic expansion, as in the notation used by this tool.
BinaryExpansion parse_binary_expansion(const std::string& token,
                                       const std::string& what) {
    if (token.empty()) {
        fail(what + "不能为空");
    }

    const bool has_dot = token.front() == '.';
    const std::size_t start = has_dot ? 1u : 0u;
    const std::size_t caret = token.find('^', start);

    if (caret == std::string::npos) {
        if (!has_dot) {
            fail(what + "必须写成 .A^B、.A、.^A 或 ^A");
        }
        const std::string prefix = token.substr(start);
        if (prefix.empty()) {
            fail(what + "的小数点后缺少二进制序列");
        }
        if (!is_bit_string(prefix)) {
            fail(what + "只能包含二进制数字 0 和 1");
        }
        if (prefix.size() > kMaxSequenceBits) {
            fail(what + "超过单个序列 " +
                 std::to_string(kMaxSequenceBits) + " 位的上限");
        }
        return BinaryExpansion{prefix, std::string()};
    }

    if (token.find('^', caret + 1) != std::string::npos) {
        fail(what + "只能包含一个 '^'");
    }

    const std::string prefix = token.substr(start, caret - start);
    const std::string period = token.substr(caret + 1);
    if (!prefix.empty() && !has_dot) {
        fail(what + "中 A 非空时必须写成 .A^B，不能省略点");
    }
    if (period.empty()) {
        fail(what + "的 '^' 后缺少循环节");
    }
    if (!prefix.empty() && !is_bit_string(prefix)) {
        fail(what + "只能包含二进制数字 0 和 1");
    }
    if (!is_bit_string(period)) {
        fail(what + "的循环节只能包含二进制数字 0 和 1");
    }
    if (prefix.size() > kMaxSequenceBits ||
        period.size() > kMaxSequenceBits) {
        fail(what + "超过单个序列 " +
             std::to_string(kMaxSequenceBits) + " 位的上限");
    }
    return BinaryExpansion{prefix, period};
}

BinaryExpansion parse_pure_period(const std::string& token,
                                  const std::string& what) {
    BinaryExpansion value = parse_binary_expansion(token, what);
    if (!value.prefix.empty() || value.period.empty()) {
        fail(what + "必须是纯循环形式 .^A（有限小数和含预周期的形式不支持）");
    }
    return value;
}

std::string format_binary(const BinaryExpansion& value) {
    std::string result = ".";
    result += value.prefix;
    if (!value.period.empty()) {
        result += '^';
        result += value.period;
    }
    return result;
}

mpz_class parse_binary_word(const std::string& word) {
    if (word.empty()) {
        return mpz_class(0);
    }
    mpz_class value;
    if (mpz_set_str(value.get_mpz_t(), word.c_str(), 2) != 0) {
        fail("内部错误：无法解析二进制序列");
    }
    return value;
}

void reduce_fraction(Fraction& value) {
    if (value.den == 0) {
        fail("内部错误：分母为零");
    }
    mpz_class gcd;
    mpz_gcd(gcd.get_mpz_t(), value.num.get_mpz_t(), value.den.get_mpz_t());
    if (gcd != 1) {
        value.num /= gcd;
        value.den /= gcd;
    }
    if (value.den < 0) {
        value.num = -value.num;
        value.den = -value.den;
    }
}

Fraction expansion_to_fraction(const BinaryExpansion& value) {
    const std::size_t prefix_len = value.prefix.size();
    const std::size_t period_len = value.period.size();
    const mpz_class prefix = parse_binary_word(value.prefix);

    Fraction result;
    if (period_len == 0) {
        result.num = prefix;
        result.den = 1;
        mpz_mul_2exp(result.den.get_mpz_t(), result.den.get_mpz_t(),
                     static_cast<mp_bitcnt_t>(prefix_len));
        reduce_fraction(result);
        return result;
    }

    const mpz_class period = parse_binary_word(value.period);
    mpz_class power_prefix = 1;
    mpz_class power_period = 1;
    mpz_mul_2exp(power_prefix.get_mpz_t(), power_prefix.get_mpz_t(),
                 static_cast<mp_bitcnt_t>(prefix_len));
    mpz_mul_2exp(power_period.get_mpz_t(), power_period.get_mpz_t(),
                 static_cast<mp_bitcnt_t>(period_len));
    const mpz_class period_mask = power_period - 1;

    // 0.A B B B... = A / 2^|A| + B / (2^|A| * (2^|B| - 1)).
    result.num = prefix * period_mask + period;
    result.den = power_prefix * period_mask;
    reduce_fraction(result);
    return result;
}

std::string format_fraction(const Fraction& value) {
    return value.num.get_str(10) + "/" + value.den.get_str(10);
}

// One long-division step.  Returns the emitted bit and updates remainder to
// 2 * remainder (mod denominator).
bool next_binary_bit(mpz_class& remainder, const mpz_class& denominator) {
    mpz_mul_2exp(remainder.get_mpz_t(), remainder.get_mpz_t(), 1);
    if (remainder >= denominator) {
        remainder -= denominator;
        return true;
    }
    return false;
}

// Produces the minimal (canonical) eventually-periodic binary expansion.
std::string fraction_to_binary(const mpz_class& input_num,
                               const mpz_class& input_den) {
    if (input_den == 0) {
        fail("分母不能为 0");
    }
    if (input_num < 0 || input_num > input_den) {
        fail("要求 0 <= X <= Y 且 Y > 0");
    }

    Fraction value{input_num, input_den};
    reduce_fraction(value);
    if (value.num == 0) {
        return ".^0";
    }
    if (value.num == value.den) {
        return ".^1";
    }

    // With X/Y reduced and 0 < X < Y, the preperiod length is the exponent
    // of 2 in Y.  The periodic tail begins at the remainder after those
    // bits, and doubling modulo the odd part of Y is a permutation, so the
    // first return to that remainder gives the minimal period.
    const mp_bitcnt_t preperiod =
        mpz_scan1(value.den.get_mpz_t(), 0);
    if (preperiod > static_cast<mp_bitcnt_t>(kMaxSequenceBits)) {
        fail("二进制展开超过单个序列 " +
             std::to_string(kMaxSequenceBits) + " 位的输出上限");
    }

    mpz_class remainder = value.num;
    std::string prefix;
    prefix.reserve(static_cast<std::size_t>(preperiod));
    for (std::size_t i = 0; i < static_cast<std::size_t>(preperiod); ++i) {
        prefix.push_back(next_binary_bit(remainder, value.den) ? '1' : '0');
    }

    if (remainder == 0) {
        // Denominator is a power of two.  The zero cases were handled above,
        // so the finite prefix is nonempty.
        return format_binary(BinaryExpansion{prefix, std::string()});
    }

    const mpz_class cycle_start = remainder;
    std::string period;
    do {
        if (period.size() >= kMaxSequenceBits) {
            fail("循环节超过单个序列 " +
                 std::to_string(kMaxSequenceBits) + " 位的输出上限");
        }
        period.push_back(
            next_binary_bit(remainder, value.den) ? '1' : '0');
    } while (remainder != cycle_start);

    return format_binary(BinaryExpansion{prefix, period});
}

std::string checked_concat(const std::string& left, const std::string& right) {
    if (left.size() > kMaxSequenceBits ||
        right.size() > kMaxSequenceBits ||
        right.size() > kMaxSequenceBits - left.size()) {
        fail("拼接结果超过单个序列 " +
             std::to_string(kMaxSequenceBits) + " 位的输出上限");
    }
    std::string result;
    result.reserve(left.size() + right.size());
    result += left;
    result += right;
    return result;
}

std::string repeat_word(const std::string& word, std::size_t count) {
    if (count == 0 || word.empty()) {
        return std::string();
    }
    std::string result;
    result.reserve(word.size() * count);
    std::string chunk = word;
    while (count != 0) {
        if ((count & 1u) != 0) {
            result += chunk;
        }
        count >>= 1u;
        if (count != 0) {
            chunk += chunk;
        }
    }
    return result;
}

std::pair<BinaryExpansion, BinaryExpansion> mss_concat(
    const std::string& a, const std::string& b, const mpz_class& n) {
    if (n < 1) {
        fail("MSS 的阶数必须是正整数");
    }
    if (a.size() + b.size() < a.size() ||
        a.size() + b.size() > kMaxSequenceBits) {
        fail("MSS 结果超过单个序列 " +
             std::to_string(kMaxSequenceBits) + " 位的输出上限");
    }
    if (n > 63) {
        fail("MSS 结果超过单个序列 " +
             std::to_string(kMaxSequenceBits) + " 位的输出上限");
    }
    const unsigned long repetitions = n.get_ui();
    const std::uint64_t factor = std::uint64_t{1} << repetitions;
    const std::uint64_t base_length =
        static_cast<std::uint64_t>(a.size() + b.size());
    if (factor > kMaxSequenceBits ||
        base_length > kMaxSequenceBits / factor) {
        fail("MSS 结果超过单个序列 " +
             std::to_string(kMaxSequenceBits) + " 位的输出上限");
    }

    std::string first = a;
    std::string second = b;
    for (unsigned long i = 0; i < repetitions; ++i) {
        std::string next_first;
        next_first.reserve(first.size() + second.size());
        next_first += first;
        next_first += second;

        std::string next_second;
        next_second.reserve(second.size() + first.size());
        next_second += second;
        next_second += first;

        first.swap(next_first);
        second.swap(next_second);
    }
    return {BinaryExpansion{std::string(), first},
            BinaryExpansion{std::string(), second}};
}

std::pair<BinaryExpansion, BinaryExpansion> f_concat(
    const std::string& a, const std::string& b, const mpz_class& n) {
    if (n < 1) {
        fail("F 的阶数必须是正整数");
    }
    if (n > kMaxSequenceBits) {
        fail("F 结果超过单个序列 " +
             std::to_string(kMaxSequenceBits) + " 位的输出上限");
    }
    const std::size_t repetitions = static_cast<std::size_t>(n.get_ui());
    if (repetitions > (kMaxSequenceBits - a.size()) / b.size() ||
        repetitions > (kMaxSequenceBits - b.size()) / a.size()) {
        fail("F 结果超过单个序列 " +
             std::to_string(kMaxSequenceBits) + " 位的输出上限");
    }

    const std::string first =
        a + repeat_word(b, repetitions);
    const std::string second =
        b + repeat_word(a, repetitions);
    return {BinaryExpansion{std::string(), first},
            BinaryExpansion{std::string(), second}};
}

std::pair<BinaryExpansion, BinaryExpansion> f_inf_concat(
    const std::string& a, const std::string& b) {
    // Limit of A B^n and B A^n as n tends to infinity.
    return {BinaryExpansion{a, b}, BinaryExpansion{b, a}};
}

void print_usage(std::ostream& out) {
    out << "用法:\n"
        << "  binfrac <X/Y>                       分数转二进制小数\n"
        << "  binfrac <.A^B|.A|.^A|^A>            二进制小数转最简分数\n"
        << "  binfrac MSS<n> .^A .^B              MSS 拼接\n"
        << "  binfrac F<n> .^A .^B                F 拼接\n"
        << "  binfrac Finf .^A .^B                F 拼接的 n -> inf 极限\n"
        << "  binfrac L+ .^A .^B .^C .^D          左拼接\n"
        << "  binfrac R+ .^A .^B .^C .^D          右拼接\n"
        << "\n"
        << "记号:\n"
        << "  .A^B 表示 0.A B B B...，A 为预周期，B 为循环节；\n"
        << "  B 省略时表示有限二进制小数；纯循环 .^B 可写成 ^B。\n"
        << "  MSS/F/L+/R+ 的操作数必须是纯循环形式 .^A，且 A 按原样参与\n"
        << "  拼接，不会先约简成最短周期。输出的二进制串保留拼接得到的\n"
        << "  形式，分数部分则总是约分后的最简分数。\n"
        << "  0 写作 .^0，1 写作 .^1。\n"
        << "  单个输出二进制串上限为 " << kMaxSequenceBits << " 位。\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);

    if (argc <= 1) {
        print_usage(std::cerr);
        return 1;
    }

    const std::string first = argv[1];
    if (first.empty()) {
        std::cerr << "error: 命令行参数不能为空\n";
        return 1;
    }
    if (first == "-h" || first == "--help" || first == "help") {
        print_usage(std::cout);
        return 0;
    }

    try {
        const std::string upper = ascii_upper(first);

        if (upper.rfind("MSS", 0) == 0) {
            if (argc != 4) {
                fail("MSS 需要两个参数：MSS<n> .^A .^B");
            }
            const mpz_class n =
                parse_positive_integer(first.substr(3), "MSS 的阶数");
            const BinaryExpansion a =
                parse_pure_period(argv[2], "MSS 的第一个操作数");
            const BinaryExpansion b =
                parse_pure_period(argv[3], "MSS 的第二个操作数");
            const auto result = mss_concat(a.period, b.period, n);
            const Fraction f1 = expansion_to_fraction(result.first);
            const Fraction f2 = expansion_to_fraction(result.second);
            std::cout << "binary: " << format_binary(result.first) << ", "
                      << format_binary(result.second) << '\n';
            std::cout << "fraction: " << format_fraction(f1) << ", "
                      << format_fraction(f2) << '\n';
            return 0;
        }

        if (upper.rfind("F", 0) == 0) {
            if (argc != 4) {
                fail("F 需要两个参数：F<n> .^A .^B 或 Finf .^A .^B");
            }
            const std::string suffix = first.substr(1);
            const BinaryExpansion a =
                parse_pure_period(argv[2], "F 的第一个操作数");
            const BinaryExpansion b =
                parse_pure_period(argv[3], "F 的第二个操作数");

            std::pair<BinaryExpansion, BinaryExpansion> result;
            if (ascii_upper(suffix) == "INF") {
                result = f_inf_concat(a.period, b.period);
            } else {
                const mpz_class n =
                    parse_positive_integer(suffix, "F 的阶数");
                result = f_concat(a.period, b.period, n);
            }
            const Fraction f1 = expansion_to_fraction(result.first);
            const Fraction f2 = expansion_to_fraction(result.second);
            std::cout << "binary: " << format_binary(result.first) << ", "
                      << format_binary(result.second) << '\n';
            std::cout << "fraction: " << format_fraction(f1) << ", "
                      << format_fraction(f2) << '\n';
            return 0;
        }

        if (upper == "L+" || upper == "R+") {
            if (argc != 6) {
                fail("L+ 和 R+ 各需要四个参数：.^A .^B .^C .^D");
            }
            const BinaryExpansion a =
                parse_pure_period(argv[2], "第一个二元组的 A");
            const BinaryExpansion b =
                parse_pure_period(argv[3], "第一个二元组的 B");
            const BinaryExpansion c =
                parse_pure_period(argv[4], "第二个二元组的 C");
            const BinaryExpansion d =
                parse_pure_period(argv[5], "第二个二元组的 D");

            std::pair<BinaryExpansion, BinaryExpansion> result;
            if (upper == "L+") {
                result = {BinaryExpansion{std::string(),
                                          checked_concat(a.period,
                                                         d.period)},
                          BinaryExpansion{std::string(),
                                          checked_concat(b.period,
                                                         c.period)}};
            } else {
                result = {BinaryExpansion{std::string(),
                                          checked_concat(a.period,
                                                         c.period)},
                          BinaryExpansion{std::string(),
                                          checked_concat(b.period,
                                                         d.period)}};
            }
            const Fraction f1 = expansion_to_fraction(result.first);
            const Fraction f2 = expansion_to_fraction(result.second);
            std::cout << "binary: " << format_binary(result.first) << ", "
                      << format_binary(result.second) << '\n';
            std::cout << "fraction: " << format_fraction(f1) << ", "
                      << format_fraction(f2) << '\n';
            return 0;
        }

        if (argc != 2) {
            fail("该模式只需要一个参数，请用 --help 查看用法");
        }

        if (first.find('/') != std::string::npos) {
            const std::size_t slash = first.find('/');
            if (first.find('/', slash + 1) != std::string::npos ||
                slash == 0 || slash + 1 == first.size()) {
                fail("分数必须写成 X/Y，且只能包含一个 '/'");
            }
            const mpz_class x = parse_decimal(first.substr(0, slash), "分子 X");
            const mpz_class y =
                parse_decimal(first.substr(slash + 1), "分母 Y");
            if (y == 0) {
                fail("分母 Y 不能为 0");
            }
            if (x > y) {
                fail("要求 X <= Y");
            }
            std::cout << "binary: " << fraction_to_binary(x, y) << '\n';
            return 0;
        }

        if (first.front() == '.' || first.front() == '^') {
            const BinaryExpansion value =
                parse_binary_expansion(first, "二进制小数");
            const Fraction fraction = expansion_to_fraction(value);
            std::cout << "fraction: " << format_fraction(fraction) << '\n';
            return 0;
        }

        fail("无法识别参数；请用 --help 查看用法");
    } catch (const std::bad_alloc&) {
        std::cerr << "error: 内存不足，无法生成结果\n";
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        std::cerr << "使用 --help 查看用法。\n";
        return 1;
    }
}
