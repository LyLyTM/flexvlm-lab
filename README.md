# flexvlm-lab

Mô hình đồ chơi **exact bằng phân số** (`fractions.Fraction`, thư viện
chuẩn thuần) về **sinh linh hoạt có neo thị giác (flexible generation)**
của VLM trong môi trường động: cặp tỉ lệ tái định hướng kịp thời /
tiếp tục phù hợp, tỉ lệ sự kiện thật (prevalence), lượt nói dài nhiều
sự kiện, hazard phát hiện theo tick, ngoại suy quy mô mô hình, sụt
giảm ngoài miền, và trần của bộ điều khiển ngoài.

Lấy cảm hứng **chỉ từ abstract** của arXiv:2612.40807 — *FlexVLMs:
Vision-Grounded Flexible Generation of VLMs in Dynamic Environments*
(Yi Zhao và 9 đồng tác giả, nộp 24/12/2026): cả mười VLM baseline,
kể cả Gemini-3.5-Flash, đều có quán tính sinh (generation inertia) với
tỉ lệ tái định hướng kịp thời dưới 10%; FlexVLMs (4B, 9B, 27B) huấn
luyện bằng supervised warm-up rồi on-policy distillation từ giáo viên
có quyền truy cập gợi ý hành động/sự kiện chỉ trong lúc huấn luyện;
đạt 74,06–79,81% tái định hướng kịp thời trên FlexBench-Main trong
khi tiếp tục phù hợp 93,43–95,33% ở các ca kiểm chứng trước sự kiện,
và tới 24,55% trên FlexBench-EgoBlind ngoài miền, so với 8,98% của
baseline tốt nhất. (Qua tìm kiếm thêm: FlexBench-Main 3.465 mẫu huấn
luyện / 1.644 mẫu kiểm tra, năm miền an toàn trọng yếu, τ=16
token/tick.)

> Lab này **không** tái lập mô hình, dữ liệu hay số đo của bài báo.
> Nó hình thức hoá số học xung quanh bằng số exact để kiểm chứng.

## Phát hiện chính (benchmark 10 bảng, 24 test)

1. **Cặp (R, C) mới là con số thật, không phải từng tỉ lệ riêng:**
   J = R + C − 1 nằm trong [0,6749; 0,7514], balanced accuracy
   83,75–87,57%. Hai chiến lược tầm thường — luôn tái định hướng
   (R=1, C=0) và không bao giờ (R=0, C=1) — đều cho J = 0 exact.
   Phần còn thiếu: bỏ sót 20,19–25,94% sự kiện, tái định hướng sai
   4,67–6,57% ca kiểm chứng.
2. **Sự kiện càng hiếm, độ chính xác thô càng nói dối:** với
   R=77%, C=94%, nếu chỉ 5% điểm kiểm tra có sự kiện thật, accuracy
   tổng 93,15% vẫn *thua* chiến lược không bao giờ tái định hướng
   (95%), và chỉ 40,31% lần tái định hướng là có căn cứ
   (precision). Hoà vốn với "không bao giờ" cần prevalence trên
   5,53–8,15% tuỳ đầu khoảng headline; ở prevalence 1%, precision
   sụp còn 11,48%.
3. **Lượt nói dài nhân rủi ro:** với R=77%, xác suất bỏ sót ít nhất
   một sự kiện là 54,35% ở 3 sự kiện và 92,67% ở 10 sự kiện trong
   cùng một lượt; phía ngược lại, 10 ca kiểm chứng với C=94% cho
   46,14% cơ hội ít nhất một lần tái định hướng sai. Tỉ lệ theo
   từng điểm kiểm tra đẹp hơn nhiều so với trải nghiệm theo lượt.
4. **Quán tính sinh là hazard theo tick rất nhỏ:** nếu cửa sổ kịp
   thời là 4 tick, baseline dưới 10% hàm ý hazard phát hiện mỗi
   tick dưới 2,6%, trong khi FlexVLMs hàm ý 28,6–33,0% — chênh hơn
   mười lần theo hazard, dù tỉ lệ headline chỉ chênh khoảng 8 lần.
5. **Quy mô mua được ít:** khoảng 74,06→79,81% trên 4B→27B (6,75×
   tham số, ghép cặp đầu khoảng chưa rõ) là 2,09 điểm phần trăm mỗi
   lần gấp đôi tham số; ngoại suy log-linear đồ chơi tới 90% cần
   ~796B tham số — con số để *không* tin, nhưng cho thấy huấn luyện
   linh hoạt chứ không phải quy mô là đòn bẩy. Continuation chỉ
   nhích 0,69 điểm mỗi lần gấp đôi.
6. **Ngoài miền giữ được khoảng một phần ba:** 24,55% là 30,76–
   33,15% của mức trong miền, nhưng vẫn gấp 2,73 lần baseline tốt
   nhất (8,98%, +15,57 điểm). Khoảng cách tuyệt đối còn lại
   75,45 điểm — lớn hơn toàn bộ khoảng cách trong miền.
7. **Bộ điều khiển ngoài đặt trần cứng (capability inversion):**
   R tổng = recall của controller × R của VLM khi được báo; controller
   recall 50% thì VLM hoàn hảo cũng chỉ đạt R=50%. Muốn khớp R=77%
   với VLM 90% khi được báo, controller phải đạt recall ≥85,56% —
   tức module yếu phải gần như không yếu nữa.
8. **Kiểm tra thưa giết tính kịp thời theo bậc thang:** cửa sổ kịp
   thời 4 tick, hazard mỗi lần kiểm tra 1/4: kiểm tra mỗi tick cho
   68,36% kịp thời, mỗi 2 tick còn 43,75%, mỗi 3–4 tick còn 25%,
   thưa hơn cửa sổ thì đúng 0% — tiết kiệm tính toán tuyến tính,
   mất tính kịp thời theo bậc.
9. **Sai số mẫu không giải thích được khoảng headline:** ở
   n=1.644, SE nhị thức của R≈77% là 1,04 điểm, của C≈94% là 0,59
   điểm — khoảng 5,75 điểm của R rộng hơn nhiễu mẫu nhiều, nên nó
   chủ yếu là khác biệt giữa các cỡ mô hình/cấu hình.

## Chạy

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/run_benchmarks.py
```

## English summary

Exact-fraction toy model around the FlexVLMs abstract
(arXiv:2612.40807): timely reorientation 74.06–79.81% with appropriate
continuation 93.43–95.33% gives Youden J in [0.6749, 0.7514] (trivial
always/never strategies score exactly 0); at 5% event prevalence raw
accuracy still loses to never-reorient and reorientation precision is
only 40.31%; over a 10-event turn the chance of missing at least one
event reaches 92.67%; baseline inertia implies a per-tick detection
hazard under 2.6% versus 28.6–33.0% for FlexVLMs (4-tick window);
4B→27B buys ~2.09pp per doubling; out-of-domain retains ~31–33% of
in-domain reorientation while beating the best baseline 2.73×; an
external controller's recall caps total reorientation multiplicatively.
Stdlib only, 24 tests, 10 benchmark tables. Inspired by the abstract
only; does not reproduce the paper.
