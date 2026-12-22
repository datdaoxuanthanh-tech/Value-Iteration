# Task 11 (6.1) & Task 12 (6.2) — Value Iteration (Lõi thuật toán, Hội tụ, Đánh giá & Xuất Policy)

**Lab 1 — Nền tảng Reinforcement Learning** | Phụ trách: **Đào Xuân Thành Đạt**
* **Đầu vào:** Mô hình MDP $(\hat{P}, \hat{R})$ từ Task 10 (Đoàn Trọng Đại) — hỗ trợ **Dạng A** (`P_hat[s][a]` hoặc `P_hat[(s, a)]` kết hợp `R_hat` dạng dict/tuple-key/ndarray) lẫn **Dạng B** (Gymnasium tuple 3/4/5 phần tử). Nếu chưa có file `.pkl`, notebook tự động thu thập 5,000 random episodes trên `CartPole-v1` và lưu lại `mdp_fallback.pkl` để Task 13 dùng chung đúng MDP.
* **Tham số khóa chung với Policy Iteration (Task 13 — Bùi Yến Nhi):** $\gamma = 0.99$, $\theta = 10^{-6}$, `MAX_ITERATIONS = 2000`.

### Cấu trúc notebook (đã vá lỗi tương thích & self-contained)
* **Phần A — Task 11 (6.1):** Chuẩn hóa MDP (`normalize_mdp`), lõi Synchronous Value Iteration (`value_iteration`), kiểm thử giải tích trên MDP 3 trạng thái.
* **Phần B — Task 12 (6.2):** Nạp/thu thập MDP `CartPole-v1`, đánh giá công bằng VI $\pi^*$ vs Random Agent (100 episodes cùng seed), trực quan hóa hội tụ & bản đồ $V^* / \pi^*$, xuất các file bàn giao cho Task 13:
  1. `value_iteration_convergence.png` — Biểu đồ hội tụ $\Delta_k$ (log), Mean/Max $V(s)$, thời gian tích lũy
  2. `value_iteration_policy_map.png` — Heatmap $V^*(s)$, bản đồ mũi tên $\pi^*(s)$, so sánh reward với Random Agent
  3. `vi_results.npz` — Mảng `V`, `Q`, `policy`, `visited_sa_mask`
  4. `vi_iteration_log.csv` — Log chi tiết từng vòng lặp (`iteration`, `delta`, `mean_v_visited`, `max_v`, `iter_time_ms`, `cum_time_ms`)
  5. `vi_optimal_policy_visited.csv` — Bảng policy tối ưu trên các state đã thăm kèm chỉ số bin 4 chiều
  6. `vi_summary.json` — Thông số & chỉ số tổng hợp để lập bảng so sánh VI vs PI
  7. `mdp_fallback.pkl` *(chỉ sinh khi `MDP_FILE = None`)* — Lưu đúng $(\hat{P}, \hat{R})$ để Task 13 nạp lại và so sánh công bằng

### Công thức Bellman Optimality

$$V_{k+1}(s) = \max_a \sum_{s'} \hat{P}(s' \mid s, a) \left[ \hat{R}(s, a, s') + \gamma (1 - d_{s'}) V_k(s') \right]$$

$$Q^*(s, a) = \sum_{s'} \hat{P}(s' \mid s, a) \left[ \hat{R}(s, a, s') + \gamma (1 - d_{s'}) V^*(s') \right], \qquad \pi^*(s) = \arg\max_a Q^*(s, a)$$
