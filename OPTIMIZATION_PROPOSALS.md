# PPL-SI: Đề xuất cải tiến thuật toán

---

## Đã thực hiện (cv_utils.py)

### CV path tracing (Z2, Z3)

`compute_sh_path` và `compute_sh_obs_path` nay trace solution path của β_sh theo z: mỗi lần fit Lasso tại z, tính Z_u interval [l_u, r_u] rồi advance z = r_u + ε. Trong mỗi sh-segment, `compute_indiv_path` trace tiếp β_indiv path theo cùng cách. Kết quả: cả hai path được tính inline cùng ABC (validation error), không cần pass g/h ra ngoài.

Đây là cùng cấu trúc path tracing đề xuất trong Proposal 7 nhưng áp dụng cho CV. LARS (breakpoints analytic) vẫn chưa làm.

### merge_cv_paths — pointer O(BM)

Dùng per-fold pointer `idx[m]` advance monotone thay vì scan tuyến tính mỗi lần. Giảm từ O(B²M) → O(BM).

### compute_cv_region — two-pointer O(n+m)

Fix bug z_mid (breakpoints bị bỏ) và tối ưu từ O(n²) → O(n+m).

### compute_Z3 — parallel Phi×fold

Cũ: for Phi → for fold → parallel(sh_segments). Mới: parallel(tất cả Phi×fold cùng lúc), mỗi task xử lý toàn bộ sh_path. Số tasks = |Λ̃| × M_folds (nhiều hơn num_segments) → tận dụng CPU tốt hơn.

---

## Đề xuất còn lại (main inference — PPL_SI.py, sub_prob.py)

## 1. Flat loop → Nested loop (khớp Algorithm 1 trong paper)

### Vấn đề

Code hiện tại (`PPL_SI.py:24–62`) dùng **một vòng while phẳng**:

```python
# identify_intervals_in_segment (PPL_SI.py)
while z < z_end:
    Yz = (a + b * z).ravel()
    YKz = Q @ Yz
    beta_sh, beta_indiv, betaK = PretrainedLasso(X, Yz, XK, YKz, ...)  # 2 Lasso solves
    # ... compute Z_u, Z_v, Z_t
    right = min(ru, rv, rt)
    z = right + 1e-5
```

Ở mỗi bước, `PretrainedLasso` fit **cả 2 stage** (pooled Lasso + fine-tune Lasso), bất kể stage nào thực sự thay đổi.

Trong khi đó, **Algorithm 1 trong paper** mô tả cấu trúc **3 vòng lặp lồng nhau**:

```
while z < z_max:                         // Vòng ngoài: β_sh active set thay đổi
    Fit pooled Lasso → O_u, S_Ou
    Z_u = [l_u, r_u]
    while z < r_u:                       // Vòng giữa: β_indiv thay đổi, β_sh GIỮ NGUYÊN
        Fit fine-tune Lasso → L_v, S_Lv
        Z_uv = Z_u ∩ Z_v = [l_uv, r_uv]
        while z < r_uv:                 // Vòng trong: chỉ sign pattern β^(K) thay đổi
            Compute Z_t analytically     // KHÔNG cần Lasso nào
            z = r_uvt
```

### Phân tích lãng phí

| `right = min(r_u, r_v, r_t)` | Cần tính lại | Code hiện tại | Lãng phí |
|---|---|---|---|
| `r_t < r_v` và `r_t < r_u` | Chỉ recombine `β^(K) = ξz + ζ` (miễn phí) | Full `PretrainedLasso` (2 Lasso) | **2 Lasso thừa** |
| `r_v < r_u` | Chỉ fine-tune Lasso (1 Lasso) | Full `PretrainedLasso` (2 Lasso) | **1 pooled Lasso thừa** |
| `r_u ≤ r_v` và `r_u ≤ r_t` | Cả 2 stage | Full `PretrainedLasso` (2 Lasso) | 0 |

**Tần suất lãng phí cao:** β_sh fit trên toàn bộ `n = Σn_k` mẫu (ổn định, ít thay đổi active set), trong khi β_indiv fit trên chỉ `n_K` mẫu (ít ổn định hơn, active set thay đổi liên tục). Do đó, `r_v < r_u` và `r_t < r_u` xảy ra **thường xuyên**.

Ví dụ cụ thể: nếu trung bình mỗi Z_u chứa 10 Z_v intervals, mỗi Z_v chứa 2 Z_t intervals:
- Code hiện tại: **20 pooled Lasso** cho mỗi Z_u interval
- Nested loop: **1 pooled Lasso** cho mỗi Z_u interval
- Pooled Lasso đắt nhất vì fit trên `n` mẫu (lớn hơn `n_K` nhiều lần)

### Giải pháp

Tách `PretrainedLasso` thành 2 giai đoạn độc lập và chỉ gọi lại giai đoạn nào thực sự cần:

```python
while z < z_end:
    # Stage 1: Pooled Lasso — chỉ fit khi vượt r_u
    beta_sh = fit_pooled_lasso(X, Yz, w_tilde)
    lu, ru = compute_Zu(...)
    phi_u, iota_u = compute_propagation_stage1(...)

    while z < ru and z < z_end:
        # Stage 2: Fine-tune — chỉ fit khi vượt r_v
        beta_indiv = fit_finetune_lasso(XK, phi_u * z + iota_u, a_tilde)
        lv, rv = compute_Zv(...)
        xi_uv, zeta_uv = compute_propagation_stage2(...)

        while z < min(ru, rv) and z < z_end:
            # Stage 3: Z_t — KHÔNG cần Lasso, chỉ tính sign pattern
            lt, rt = compute_Zt(betaK_info, xi_uv, zeta_uv)
            right = min(ru, rv, rt)
            # ... check M_obs, append interval
            z = right + 1e-5
```

### Ước tính speedup: **10–20×**

---

## 2. Tránh xây dựng ma trận chiếu n×n

### Vấn đề

Trong `compute_Zu` (`sub_prob.py:47–55`):

```python
proj = np.eye(n) - X_tildeO @ X_tildeO_plus    # Ma trận n × n
temp1 = X_tildeOc.T @ proj                       # |Oc| × n nhân n × n
term_b = (temp1 @ b).ravel()                     # |Oc| × n nhân n × 1
term_a = temp1 @ a                               # |Oc| × n nhân n × 1
```

`np.eye(n)` tạo ma trận đơn vị `n×n`, sau đó `proj` là `n×n`. Cả hai dùng `O(n²)` bộ nhớ và phép nhân `O(|Oc|·n²)`. Với n = 500, `proj` chiếm 250K phần tử; n = 2000 thì 4M phần tử. Tương tự tại `compute_Zv` (`sub_prob.py:86–100`) với `np.eye(nK)`.

### Giải pháp

Sử dụng tính chất:

```
X_Oc^T @ (I - X_O X_O⁺) = X_Oc^T - (X_Oc^T @ X_O) @ X_O_plus
```

Tính trực tiếp mà không tạo ma trận chiếu:

```python
# Không cần proj = np.eye(n) - ...
XOc_XO = X_tildeOc.T @ X_tildeO             # |Oc| × |O|   (nhỏ)
temp1 = X_tildeOc.T - XOc_XO @ X_tildeO_plus  # |Oc| × n   (không cần n×n trung gian)
```

### Ước tính speedup: **2–5×** cho `compute_Zu`/`compute_Zv`, giảm bộ nhớ `O(n²)` → `O(|Oc|·n)`

---

## 3. Precompute Gram matrix G = X^T X

### Vấn đề

Mỗi z-step, `compute_Zu` tính:

```python
inv = pinv(X_tildeO.T @ X_tildeO)    # O(n·|O|² + |O|³)
X_tildeO_plus = inv @ X_tildeO.T     # O(|O|²·n)
X_tildeO_plus @ b                     # O(|O|·n)
X_tildeO_plus @ a                     # O(|O|·n)
```

Tổng chi phí: **O(n·|O|²)** mỗi step, bởi mỗi lần đều phải nhân ma trận `X_O` (`n × |O|`) với chính nó.

Tương tự trong `calculate_phi_iota_xi_zeta` (`sub_prob.py:132–164`), `pinv(X_O.T @ X_O)` **tính lại lần nữa** cho cùng `X_O`.

### Giải pháp

Precompute **một lần** trước vòng lặp:

```python
G  = X.T @ X     # Gram matrix p* × p*, O(n·p²) — làm 1 lần
Xb = X.T @ b     # p* × 1,  O(n·p) — làm 1 lần
Xa = X.T @ a     # p* × 1,  O(n·p) — làm 1 lần
```

Trong mỗi z-step, thay thế:

```python
X_O.T @ X_O   →  G[O][:, O]       # Indexing O(|O|²) thay vì O(n|O|²)
X_O.T @ b     →  Xb[O]            # Indexing O(|O|) thay vì O(n|O|)
X_O.T @ a     →  Xa[O]            # Indexing O(|O|) thay vì O(n|O|)
X_Oc.T @ X_O  →  G[Oc][:, O]      # Indexing thay vì phép nhân
```

Khi kết hợp với **Đề xuất 2** (loại bỏ ma trận chiếu), toàn bộ `compute_Zu` chỉ cần:

```python
inv = pinv(G[O][:, O])                          # O(|O|³)
psi0 = (-SO * (inv @ Xb[O])).ravel()            # O(|O|²)
gamma0 = (SO * ((inv @ Xa[O]) - ...)).ravel()   # O(|O|²)
term_b = (Xb[Oc] - G[Oc][:,O] @ inv @ Xb[O])   # O(|Oc|·|O|)
```

Giảm mỗi z-step từ **O(n · p)** → **O(|O|² + |O|·|Oc|)**.

### Ước tính speedup: **n / |O|** lần (thường **10–100×** trong bài toán high-dim sparse)

---

## 4. Vectorize `compute_interval_from_inequalities`

### Vấn đề

`sub_prob.py:5–19`:

```python
def compute_interval_from_inequalities(A, B):
    l, r = -np.inf, np.inf
    for i in range(len(A)):          # Python for-loop
        if A[i] == 0:
            if B[i] < 0:
                return np.inf, -np.inf
        elif A[i] > 0:
            r = min(r, B[i] / A[i])
        else:
            l = max(l, B[i] / A[i])
    return l, r
```

Hàm này gọi **3 lần/z-step** (cho Z_u, Z_v, Z_t), mỗi lần lặp ~3p iterations. Với p = 500: **4500 Python iterations/z-step**.

### Giải pháp

```python
def compute_interval_from_inequalities(A, B):
    A = np.asarray(A)
    B = np.asarray(B)

    # Trường hợp infeasible: ψ_i = 0 và γ_i < 0
    zero_mask = A == 0
    if np.any(zero_mask & (B < 0)):
        return np.inf, -np.inf

    # Loại bỏ ψ_i = 0 (γ_i ≥ 0 → satisfied trivially)
    nonzero = ~zero_mask
    A_nz = A[nonzero]
    ratios = B[nonzero] / A_nz

    pos = A_nz > 0
    neg = ~pos

    r = np.min(ratios[pos]) if np.any(pos) else np.inf
    l = np.max(ratios[neg]) if np.any(neg) else -np.inf

    return l, r
```

### Ước tính speedup: **5–10×** cho hàm này (numpy vectorized vs Python loop)

---

## 5. Liệt kê Z_t breakpoints analytically

### Vấn đề

Trong vùng Z_u ∩ Z_v cố định, `β^(K)(z) = ξ·z + ζ` là **hoàn toàn affine**, với ξ và ζ đã được tính trong `calculate_phi_iota_xi_zeta`. Tuy nhiên, code hiện tại vẫn gọi `PretrainedLasso` để tìm active set tại mỗi z-step trong vòng Z_t.

### Giải pháp

Các breakpoint của Z_t là chính xác tại **các điểm zero-crossing** của `β^(K)_j(z)`:

```
z_break_j = -ζ_j / ξ_j    cho mỗi j ∈ C_u ∪ D_v  (các feature có ξ_j ≠ 0)
```

Sắp xếp danh sách `z_break` trong khoảng `[l_uv, r_uv]`:

```python
# Tại z = z_break_j, β^(K)_j đổi dấu → active set pattern thay đổi
breakpoints = [-zeta[j] / xi[j] for j in range(p) if abs(xi[j]) > 1e-15]
breakpoints = sorted([z for z in breakpoints if l_uv <= z <= r_uv])
```

Giữa 2 breakpoints liên tiếp, sign pattern của `β^(K)` là hằng số → **có thể liệt kê tất cả Z_t intervals mà không fit Lasso nào**. Chỉ cần kiểm tra `sign(ξ·z_mid + ζ)` tại trung điểm mỗi đoạn và so với M_obs.

### Ước tính speedup: loại bỏ **T_{u,v} Lasso solves** cho mỗi Z_u ∩ Z_v interval, thay bằng `O(p log p)` sort

---

## 6. Tránh copy sub-matrix thừa trong `construct_active_set`

### Vấn đề

`utils.py:24–25`:

```python
X_active = X[:, active_set]       # copy n × |O| array
X_inactive = X[:, inactive_set]   # copy n × |Oc| array
```

Được gọi **3 lần/z-step** (cho β_sh, β_indiv, betaK), tạo **6 array copies**. Tổng bộ nhớ allocated: ~`3 × n × p` mỗi step (dù dữ liệu gốc X không đổi). Khi Z_u chưa thay đổi, `construct_active_set(beta_sh, X)` sẽ nên được cache.

### Giải pháp

Kết hợp chặt chẽ với **Đề xuất 1** (nested loop) — khi ở trong vòng giữa hoặc vòng trong, cache `beta_sh_info`:

```python
# Vòng ngoài: chỉ tính beta_sh_info khi Z_u thay đổi
beta_sh_info = construct_active_set(beta_sh, X)  # tính 1 lần cho mỗi u

while z < ru:
    # Vòng giữa: chỉ tính beta_indiv_info khi Z_v thay đổi
    beta_indiv_info = construct_active_set(beta_indiv, XK)  # tính 1 lần cho mỗi v

    while z < min(ru, rv):
        # Vòng trong: chỉ cần betaK_info (nhỏ, cheap)
        betaK_info = construct_active_set(betaK, XK)
```

Ngoài ra, nếu dùng **Đề xuất 3** (Gram precompute), thì `X_active` và `X_inactive` hầu như không cần thiết nữa (thay bằng indexing vào G).

### Ước tính speedup: giảm **memory allocation + copy time**, minor nhưng cộng dồn

---

## 7. Parametric Lasso path tracing (LARS/Homotopy) — main inference

### Bối cảnh

CV computation (cv_utils.py) **đã** dùng path tracing: trace β_sh và β_indiv path bằng cách fit Lasso tại mỗi breakpoint và advance theo Z_u/Z_v interval. Proposal này áp dụng cùng idea cho **main inference** (`identify_intervals_in_segment`), đồng thời thay thế iterative Lasso solves bằng **LARS analytic breakpoints** để không cần fit Lasso lại từ đầu mỗi step.

### Cải tiến gốc rễ

Lasso solution path theo tham số z là **piecewise-linear** (nghiệm Lasso affine trong z giữa các breakpoints). Thay vì fit Lasso lại tại mỗi breakpoint, có thể **trace chính xác toàn bộ solution path** bằng phương pháp LARS hoặc parametric programming:

**Bước 1: Trace β_sh path**

Bài toán pooled Lasso với Y(z) = a + bz:

$$\hat{\beta}^{sh}(z) = \arg\min_\beta \frac{1}{2}\|a + bz - X\beta\|^2 + \sum w_j|\beta_j|$$

Nghiệm là piecewise-linear trong z. Các breakpoints (nơi active set thay đổi) tính được **analytically** bằng LARS: tại Z_u boundary, chính xác một biến vào hoặc ra khỏi active set. Breakpoint tiếp theo là nghiệm của phương trình tuyến tính (tính trong O(p)).

→ **Trả về tất cả Z_u intervals trong một lần trace O(U·p²)**, không cần U Lasso solves riêng lẻ.

**Bước 2: Trace β_indiv path cho mỗi Z_u piece**

Trong mỗi Z_u interval, β_sh(z) là affine → effective response `φ_u·z + ι_u` cũng affine trong z:

$$\hat{\beta}^{indiv}(z) = \arg\min_\beta \frac{1}{2}\|\phi_u z + \iota_u - X^{(K)}\beta\|^2 + \sum \tilde{a}_j|\beta_j|$$

Đây lại là parametric Lasso trong z → trace bằng LARS cho toàn bộ Z_v breakpoints.

→ **O(V_u · p²) cho mỗi Z_u interval**, thay vì V_u Lasso solves.

**Bước 3: Z_t — analytical (Đề xuất 5)**

β^(K)(z) = ξ·z + ζ đã biết → sort breakpoints, kiểm tra sign pattern. **Không cần Lasso.**

### So sánh tổng thể

| Approach | Pooled Lasso cost | Target Lasso cost | Z_t cost |
|---|---|---|---|
| Code hiện tại (flat) | `Σ_u Σ_v T_{u,v}` solves × O(np²) | Same | Same |
| Nested loop (Đề xuất 1) | `U` solves × O(np²) | `Σ_u V_u` solves × O(n_K p²) | FREE |
| + Gram (Đề xuất 3) | `U` solves × O(np²) | `Σ_u V_u` solves × O(n_K p²) | FREE |
| LARS path tracing | 1 trace × O(U·p²) | `U` traces × O(V_u·p²) | FREE |

### Ước tính speedup: **50–200×** (kết hợp loại bỏ Lasso solves + giảm matrix complexity)

### Tham khảo

- **LARS**: Efron, Hastie, Johnstone, Tibshirani (2004). *Least Angle Regression*. Annals of Statistics.
- **Parametric Lasso**: Rosset, Zhu (2007). *Piecewise linear regularized solution paths*.
- **Parametric programming cho SI**: Duy, Takeuchi (2022). *More powerful conditional selective inference for generalized Lasso*.

