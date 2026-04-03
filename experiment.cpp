#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <iomanip>
#include <numeric>
#include <functional>
#include <cmath>

using namespace std;
using namespace std::chrono;

// 防止内联，确保我们测量的是函数逻辑本身，而不是被编译器合并
#ifdef _WIN32
    #define NOINLINE __declspec(noinline)
#else
    #define NOINLINE __attribute__((noinline))
#endif

// ==========================================
// 任务 1：矩阵向量乘法 (Cache 性能测试)
// ==========================================

// 1.1 朴素算法：列优先访问 (Stride-N 访问，Cache 不友好)
NOINLINE
void matrix_vector_naive(const double* matrix, const double* vec, double* result, int n) {
    for (int j = 0; j < n; j++) {
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            sum += matrix[i * n + j] * vec[i];
        }
        result[j] = sum;
    }
}

// 1.2 优化算法：行优先访问 (连续内存访问，Cache 友好)
NOINLINE
void matrix_vector_optimized(const double* matrix, const double* vec, double* result, int n) {
    // 初始化 result 为 0，因为我们要累加
    std::fill(result, result + n, 0.0);

    for (int i = 0; i < n; i++) {
        double r = vec[i];
        const double* row_ptr = &matrix[i * n]; // 缓存行指针，减少计算
        for (int j = 0; j < n; j++) {
            result[j] += row_ptr[j] * r;
        }
    }
}

// ==========================================
// 任务 2：求和 (ILP 与 循环展开测试)
// ==========================================

// 2.1 朴素求和
NOINLINE
double sum_naive(const double* data, int n) {
    double total = 0.0;
    for (int i = 0; i < n; i++) {
        total += data[i];
    }
    return total;
}

// 2.2 2路超标量 (ILP)
NOINLINE
double sum_ilp_2way(const double* data, int n) {
    double sum1 = 0.0, sum2 = 0.0;
    int i = 0;
    for (; i < n - 1; i += 2) {
        sum1 += data[i];
        sum2 += data[i + 1];
    }
    for (; i < n; i++) sum1 += data[i];
    return sum1 + sum2;
}

// 2.3 手动 4路循环展开
NOINLINE
double sum_unrolled_4(const double* data, int n) {
    double sum = 0.0;
    int i = 0;
    // 主循环：每次处理4个
    for (; i <= n - 4; i += 4) {
        sum += data[i] + data[i+1] + data[i+2] + data[i+3];
    }
    // 剩余部分
    for (; i < n; i++) sum += data[i];
    return sum;
}

// 2.4 手动 8路循环展开 + SIMD 提示 (利用现代 CPU 向量单元)
NOINLINE
double sum_unrolled_8_simd(const double* data, int n) {
    double sum = 0.0;
    int i = 0;
    // 使用 OpenMP SIMD 指令提示编译器向量化，即使不展开也能加速
    // 这里结合手动展开，最大化吞吐量
    for (; i <= n - 8; i += 8) {
        #pragma omp simd reduction(+:sum)
        for(int k=0; k<8; ++k) {
             sum += data[i+k];
        }
    }
    for (; i < n; i++) sum += data[i];
    return sum;
}

// 2.5 模板元编程 / 递归展开 (编译期优化思路)
// 注意：这通常用于极小的固定大小数组，这里仅做演示，实际大数组仍需运行时循环
template<int UnrollFactor>
double sum_template(const double* data, int n) {
    double acc[UnrollFactor] = {0};
    int i = 0;
    for (; i <= n - UnrollFactor; i += UnrollFactor) {
        #pragma unroll // 提示编译器完全展开
        for(int k=0; k<UnrollFactor; ++k) {
            acc[k] += data[i+k];
        }
    }
    double total = 0;
    for(int k=0; k<UnrollFactor; ++k) total += acc[k];
    for (; i < n; i++) total += data[i];
    return total;
}

// ==========================================
// 辅助工具：高精度计时与基准测试
// ==========================================

// 运行多次取最小值，减少系统抖动误差
template<typename Func, typename... Args>
double benchmark(int iterations, Func func, Args&&... args) {
    vector<long long> times;
    times.reserve(iterations);

    // 暖机
    func(std::forward<Args>(args)...);

    for (int i = 0; i < iterations; ++i) {
        auto start = high_resolution_clock::now();
        func(std::forward<Args>(args)...);
        auto end = high_resolution_clock::now();
        auto duration = duration_cast<microseconds>(end - start).count();
        times.push_back(duration);
    }

    // 返回最小耗时
    return *min_element(times.begin(), times.end());
}

int main() {
    cout << "CPU: AMD Ryzen 7 8845H (L1: 512KB, L2: 8MB, L3: 16MB)" << endl;
    cout << "------------------------------------------------------" << endl;
    cout << fixed << setprecision(4);

    // ==========================================
    // 实验 1：矩阵规模对 Cache 的影响
    // ==========================================
    vector<int> matrix_sizes = {1024, 2048, 4096, 8192};
    const int BENCH_ITER = 3; // 矩阵运算较慢，少测几次

    cout << "\n=== 实验 1: 矩阵规模与 Cache 局部性分析 ===" << endl;
    cout << "说明: N=1024(8MB)在L3内, N=4096(128MB)溢出L3" << endl;
    cout << left << setw(10) << "Size(N)" << setw(15) << "Naive(us)" << setw(15) << "Opt(us)" << "Speedup" << endl;

    for (int n : matrix_sizes) {
        size_t size_bytes = n * n * sizeof(double);
        vector<double> matrix(n * n, 1.000001); // 防止编译器优化乘法
        vector<double> vec(n, 2.0);
        vector<double> result(n, 0.0);

        // 转换指针以匹配函数签名
        double* m_ptr = matrix.data();
        double* v_ptr = vec.data();
        double* r_ptr = result.data();

        double t_naive = benchmark(BENCH_ITER, matrix_vector_naive, m_ptr, v_ptr, r_ptr, n);

        // 重置结果
        fill(result.begin(), result.end(), 0.0);
        double t_opt = benchmark(BENCH_ITER, matrix_vector_optimized, m_ptr, v_ptr, r_ptr, n);

        cout << left << setw(10) << n
             << setw(15) << t_naive
             << setw(15) << t_opt
             << (t_naive / t_opt) << "x" << endl;
    }

    // ==========================================
    // 实验 2：求和算法与指令级并行 (ILP)
    // ==========================================
    const int SUM_N = 100000000; // 1亿个数，约 760MB
    vector<double> data(SUM_N, 1.0001);
    const int SUM_BENCH_ITER = 10;

    cout << "\n=== 实验 2: 求和算法与超标量/展开优化 ===" << endl;
    cout << "数据量: " << SUM_N << " doubles (~763 MB, 远超 Cache)" << endl;

    volatile double sink; // 防止优化

    // 1. 朴素
    double t1 = benchmark(SUM_BENCH_ITER, [&]() { sink = sum_naive(data.data(), SUM_N); });
    // 2. 2路 ILP
    double t2 = benchmark(SUM_BENCH_ITER, [&]() { sink = sum_ilp_2way(data.data(), SUM_N); });
    // 3. 4路展开
    double t3 = benchmark(SUM_BENCH_ITER, [&]() { sink = sum_unrolled_4(data.data(), SUM_N); });
    // 4. 8路 + SIMD
    double t4 = benchmark(SUM_BENCH_ITER, [&]() { sink = sum_unrolled_8_simd(data.data(), SUM_N); });
    // 5. 模板元编程 (16路)
    double t5 = benchmark(SUM_BENCH_ITER, [&]() { sink = sum_template<16>(data.data(), SUM_N); });

    cout << left << setw(20) << "1. 朴素链式" << setw(12) << t1 << "us" << endl;
    cout << left << setw(20) << "2. 2路 ILP" << setw(12) << t2 << "us" << " (" << t1/t2 << "x)" << endl;
    cout << left << setw(20) << "3. 4路展开" << setw(12) << t3 << "us" << " (" << t1/t3 << "x)" << endl;
    cout << left << setw(20) << "4. 8路+SIMD" << setw(12) << t4 << "us" << " (" << t1/t4 << "x)" << endl;
    cout << left << setw(20) << "5. 模板16路" << setw(12) << t5 << "us" << " (" << t1/t5 << "x)" << endl;

    // ==========================================
    // 实验 3：浮点数精度与顺序
    // ==========================================
    cout << "\n=== 实验 3: 浮点数运算顺序对精度的影响 ===" << endl;
    // 使用极小和极大的数混合，更容易暴露精度问题
    vector<double> precision_data = {1e20, 1.0, -1e20, 1.0}; // 理想结果应为 2.0
    // 重复填充以放大效应
    vector<double> large_prec_data;
    for(int i=0; i<100000; ++i) large_prec_data.insert(large_prec_data.end(), precision_data.begin(), precision_data.end());

    double r_naive = sum_naive(large_prec_data.data(), large_prec_data.size());
    double r_ilp = sum_ilp_2way(large_prec_data.data(), large_prec_data.size());

    cout << "测试数据: {1e20, 1, -1e20, 1} * 100000 (理论结果: 200000)" << endl;
    cout << "朴素求和 (左结合): " << r_naive << " (误差: " << abs(r_naive - 200000.0) << ")" << endl;
    cout << "ILP 求和 (并行):   " << r_ilp << " (误差: " << abs(r_ilp - 200000.0) << ")" << endl;
    cout << "分析: 改变加法顺序会改变舍入误差的累积路径。" << endl;

    return 0;
}