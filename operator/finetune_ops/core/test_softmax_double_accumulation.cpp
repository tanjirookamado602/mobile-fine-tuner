#include "lm_loss.h"
#include "ops.h"
#ifdef USE_NEW_AUTOGRAD_ENGINE
#include "autograd_engine.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace ops;

namespace {

void require_rel_close(double actual, double expected, double tol, const std::string& name) {
    const double denom = std::max(1.0, std::fabs(expected));
    const double rel = std::fabs(actual - expected) / denom;
    if (!std::isfinite(rel) || rel > tol) {
        std::cerr << "[FAIL] " << name << ": actual=" << actual
                  << " expected=" << expected << " rel=" << rel << " tol=" << tol << std::endl;
        std::exit(1);
    }
}

void require_max_abs_close(const TensorPtr& actual, const std::vector<float>& expected,
                           double tol, const std::string& name) {
    const float* a = actual->data<float>();
    double max_abs = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(a[i]) - static_cast<double>(expected[i])));
    }
    if (!std::isfinite(max_abs) || max_abs > tol) {
        std::cerr << "[FAIL] " << name << ": max_abs=" << max_abs << " tol=" << tol << std::endl;
        std::exit(1);
    }
}

std::vector<float> make_large_vocab_logits(int64_t rows, int64_t vocab, float offset) {
    std::vector<float> out(static_cast<size_t>(rows * vocab));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t v = 0; v < vocab; ++v) {
            double phase = 0.013 * static_cast<double>(v) + 0.37 * static_cast<double>(r + 1);
            double x = std::sin(phase) * 3.5 + std::cos(0.0071 * static_cast<double>(v)) * 1.5 + offset;
            out[static_cast<size_t>(r * vocab + v)] = static_cast<float>(x);
        }
    }
    return out;
}

void compute_row_stats_f64(const float* row, int64_t V, float& max_f, double& sum_d, double& lse_d) {
    max_f = -std::numeric_limits<float>::infinity();
    for (int64_t v = 0; v < V; ++v) {
        max_f = std::max(max_f, row[v]);
    }
    sum_d = 0.0;
    for (int64_t v = 0; v < V; ++v) {
        sum_d += std::exp(static_cast<double>(row[v] - max_f));
    }
    lse_d = static_cast<double>(max_f) + std::log(sum_d);
}

void clear_engine() {
#ifdef USE_NEW_AUTOGRAD_ENGINE
    ops::autograd::Engine::instance().clear_graph();
#endif
}

}  // namespace

int main() {
    constexpr int64_t V = 151936;  // Qwen2.5 vocabulary width where FP32 exp sum drifts ~5e-5

    // 1. Test softmax & log_softmax forward precision at V=151936
    {
        const int64_t B = 2;
        auto x_vals = make_large_vocab_logits(B, V, 0.0f);
        auto x = std::make_shared<Tensor>(std::vector<int64_t>{B, V}, x_vals.data(), kFloat32, kCPU);

        auto probs = softmax(x, -1);
        auto log_probs = log_softmax(x, -1);
        const float* pd = probs->data<float>();
        const float* lpd = log_probs->data<float>();

        for (int64_t b = 0; b < B; ++b) {
            const float* row = x_vals.data() + b * V;
            float max_f = 0.0f;
            double sum_d = 0.0, lse_d = 0.0;
            compute_row_stats_f64(row, V, max_f, sum_d, lse_d);

            double cpp_prob_sum = 0.0;
            double max_prob_err = 0.0;
            double max_lsm_err = 0.0;
            for (int64_t v = 0; v < V; ++v) {
                cpp_prob_sum += static_cast<double>(pd[b * V + v]);
                double p_ref = std::exp(static_cast<double>(row[v] - max_f)) / sum_d;
                double lp_ref = static_cast<double>(row[v]) - lse_d;
                max_prob_err = std::max(max_prob_err, std::fabs(static_cast<double>(pd[b * V + v]) - p_ref));
                max_lsm_err = std::max(max_lsm_err, std::fabs(static_cast<double>(lpd[b * V + v]) - lp_ref));
            }
            require_rel_close(cpp_prob_sum, 1.0, 2e-6, "softmax row sum");
            if (max_prob_err > 1e-6 || max_lsm_err > 2e-6) {
                std::cerr << "[FAIL] row " << b << " max_prob_err=" << max_prob_err
                          << " max_lsm_err=" << max_lsm_err << std::endl;
                return 1;
            }
        }
        std::cout << "[PASS] softmax & log_softmax V=" << V << " match FP64 reference (<2e-6)\n";
    }

    // 2. Test cross_entropy_loss (mean, sum, none) & backward at V=151936 with ignore_index=-100
    {
        const int64_t B = 4;
        auto x_vals = make_large_vocab_logits(B, V, 0.25f);
        std::vector<int32_t> tgt_vals = {42, -100, 123456, 7};
        auto targets = std::make_shared<Tensor>(std::vector<int64_t>{B}, tgt_vals.data(), kInt32, kCPU);

        double sum_ref = 0.0;
        std::vector<float> none_ref(static_cast<size_t>(B), 0.0f);
        std::vector<float> grad_ref(static_cast<size_t>(B * V), 0.0f);
        int valid = 0;
        for (int64_t b = 0; b < B; ++b) {
            if (tgt_vals[b] == -100) continue;
            valid++;
            const float* row = x_vals.data() + b * V;
            float max_f = 0.0f;
            double sum_d = 0.0, lse_d = 0.0;
            compute_row_stats_f64(row, V, max_f, sum_d, lse_d);
            double nll = lse_d - static_cast<double>(row[tgt_vals[b]]);
            none_ref[static_cast<size_t>(b)] = static_cast<float>(nll);
            sum_ref += nll;
            for (int64_t v = 0; v < V; ++v) {
                double p = std::exp(static_cast<double>(row[v] - max_f)) / sum_d;
                double g = (v == tgt_vals[b]) ? (p - 1.0) : p;
                grad_ref[static_cast<size_t>(b * V + v)] = static_cast<float>(g / 3.0);
            }
        }
        const double mean_ref = sum_ref / static_cast<double>(valid);

        auto x_none = std::make_shared<Tensor>(std::vector<int64_t>{B, V}, x_vals.data(), kFloat32, kCPU);
        auto l_none = cross_entropy_loss(x_none, targets, "none");
        require_max_abs_close(l_none, none_ref, 2e-6, "cross_entropy_loss(none)");

        auto x_sum = std::make_shared<Tensor>(std::vector<int64_t>{B, V}, x_vals.data(), kFloat32, kCPU);
        auto l_sum = cross_entropy_loss(x_sum, targets, "sum");
        require_rel_close(l_sum->data<float>()[0], sum_ref, 1e-6, "cross_entropy_loss(sum)");

        auto x_mean = std::make_shared<Tensor>(std::vector<int64_t>{B, V}, x_vals.data(), kFloat32, kCPU);
        x_mean->set_requires_grad(true);
        auto l_mean = cross_entropy_loss(x_mean, targets, "mean");
        require_rel_close(l_mean->data<float>()[0], mean_ref, 1e-6, "cross_entropy_loss(mean)");
        l_mean->backward();
        require_max_abs_close(x_mean->grad(), grad_ref, 1e-6, "cross_entropy_loss grad_input");
        clear_engine();

        std::cout << "[PASS] cross_entropy_loss (none/sum/mean) & backward V=" << V
                  << " match FP64 reference (<2e-6)\n";
    }

    // 3. Test lm_cross_entropy & LMCrossEntropyBackward at V=151936 with shifted ignore_index
    {
        const int64_t B = 1, S = 4;
        auto x_vals = make_large_vocab_logits(S, V, -0.15f);
        // Shifted labels: s=0 -> label[1]=1000, s=1 -> label[2]=90000, s=2 -> label[3]=-100
        std::vector<int32_t> lbl_vals = {-100, 1000, 90000, -100};
        auto labels = std::make_shared<Tensor>(std::vector<int64_t>{B, S}, lbl_vals.data(), kInt32, kCPU);

        double loss_sum_ref = 0.0;
        std::vector<float> grad_ref(static_cast<size_t>(S * V), 0.0f);
        const int valid_cnt = 2;
        for (int64_t s = 0; s + 1 < S; ++s) {
            int32_t y = lbl_vals[static_cast<size_t>(s + 1)];
            if (y == -100) continue;
            const float* row = x_vals.data() + s * V;
            float max_f = 0.0f;
            double sum_d = 0.0, lse_d = 0.0;
            compute_row_stats_f64(row, V, max_f, sum_d, lse_d);
            loss_sum_ref += (lse_d - static_cast<double>(row[y]));
            for (int64_t v = 0; v < V; ++v) {
                double p = std::exp(static_cast<double>(row[v] - max_f)) / sum_d;
                double g = (v == y) ? (p - 1.0) : p;
                grad_ref[static_cast<size_t>(s * V + v)] = static_cast<float>(g / static_cast<double>(valid_cnt));
            }
        }

        auto logits_sum = std::make_shared<Tensor>(std::vector<int64_t>{B, S, V}, x_vals.data(), kFloat32, kCPU);
        auto lm_sum = lm_cross_entropy(logits_sum, labels, -100, "sum");
        require_rel_close(lm_sum->data<float>()[0], loss_sum_ref, 1e-6, "lm_cross_entropy(sum)");

        auto logits = std::make_shared<Tensor>(std::vector<int64_t>{B, S, V}, x_vals.data(), kFloat32, kCPU);
        logits->set_requires_grad(true);
        auto lm_mean = lm_cross_entropy(logits, labels, -100, "mean");
        require_rel_close(lm_mean->data<float>()[0], loss_sum_ref / valid_cnt, 1e-6, "lm_cross_entropy(mean)");
        lm_mean->backward();
        require_max_abs_close(logits->grad(), grad_ref, 1e-6, "LMCrossEntropyBackward grad_logits");
        clear_engine();

        std::cout << "[PASS] lm_cross_entropy & LMCrossEntropyBackward V=" << V
                  << " match FP64 reference (<1e-6)\n";
    }

    return 0;
}
