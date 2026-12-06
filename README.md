<div align="center">

<img src="src/interfaces/static/uet-logo.png" alt="UET Chatbot Logo" width="150" />

# 🎓 UET Chatbot — Trợ Lý Ảo Tra Cứu Quy Chế & Học Vụ VNU-UET

**Trợ lý AI chuyên biệt dành cho sinh viên, thí sinh và cán bộ Trường Đại học Công nghệ – Đại học Quốc gia Hà Nội (VNU-UET).**  
Tra cứu nhanh quy chế đào tạo, điểm chuẩn, học phí, học bổng, chương trình đào tạo và thủ tục hành chính — **chính xác, dễ hiểu và luôn có trích dẫn văn bản gốc.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Web UI](https://img.shields.io/badge/Giao%20di%E1%BB%87n-Web%20%26%20CLI-0054A6)](#-hướng-dẫn-cài-đặt--sử-dụng-nhanh)
[![Voice Chat](https://img.shields.io/badge/H%E1%BB%97%20tr%E1%BB%A3-Live%20Voice%20Chat-10B981)](#-tính-năng-nổi-bật-dành-cho-người-dùng)
[![Version](https://img.shields.io/badge/Phi%C3%AAn%20b%E1%BA%A3n-v3.0-F59E0B)](CHANGELOG.md)

[Giới thiệu](#-giới-thiệu) •
[Tính năng nổi bật](#-tính-năng-nổi-bật-dành-cho-người-dùng) •
[Phạm vi hỗ trợ](#-phạm-vi-kiến-thức--chủ-đề-hỗ-trợ) •
[Câu hỏi mẫu](#-gợi-ý-câu-hỏi-mẫu--mẹo-hỏi-hiệu-quả) •
[Cài đặt & Sử dụng](#-hướng-dẫn-cài-đặt--sử-dụng-nhanh) •
[Độ tin cậy](#-độ-chính-xác--độ-tin-cậy) •
[FAQ](#-câu-hỏi-thường-gặp-faq)

</div>

---

## 🌟 Giới thiệu

Trong quá trình học tập tại **Trường Đại học Công nghệ – ĐHQGHN (VNU-UET)**, sinh viên và thí sinh thường mất nhiều thời gian để tìm câu trả lời cho các thắc mắc học vụ vì:
- Văn bản quy chế, chương trình đào tạo và thông báo tuyển sinh nằm rải rác trên nhiều cổng thông tin của Trường và các Khoa/Viện.
- Ngôn ngữ trong văn bản quy chế mang tính hành chính – pháp lý, khác với cách hỏi đời thường của sinh viên *(ví dụ: "tạch môn", "học cải thiện", "nợ chuẩn tiếng Anh", "bảo vệ sớm")*.
- Các công cụ AI đa dụng (như ChatGPT, Gemini...) dễ bị nhầm lẫn quy chế giữa các trường đại học khác nhau hoặc đưa ra con số không chính xác về GPA, tín chỉ hay điểm chuẩn.

**UET Chatbot** ra đời để giải quyết trọn vẹn bài toán đó:
- Được xây dựng trên kho tri thức hợp nhất gồm **701 văn bản chính thống của VNU-UET** (tương đương **18.552 đoạn tri thức** và mạng lưới **14.037 thực thể** liên kết chéo).
- Mọi câu trả lời đều **bám sát tài liệu lưu trữ của nhà trường**, trình bày ngắn gọn, trực quan và **đi kèm nguồn căn cứ quy chế** để bạn kiểm chứng ngay lập tức.
- Biết **từ chối lịch sự** khi câu hỏi nằm ngoài phạm vi UET hoặc chưa có dữ liệu chính thức, tuyệt đối không trả lời phỏng đoán.

---

## ✨ Tính năng nổi bật dành cho người dùng

| Tính năng | Trải nghiệm thực tế mang lại cho bạn |
| :--- | :--- |
| 💬 **Hỏi đáp bằng ngôn ngữ tự nhiên** | Hỏi thoải mái như đang nhắn tin với cố vấn học tập. Hệ thống hiểu tốt cả khẩu ngữ, từ viết tắt của sinh viên UET *(CNTT, CLC, GPA, ĐRL, KLTN, học cải thiện, cảnh báo học vụ...)*. |
| 📌 **Trích dẫn căn cứ minh bạch** | Mỗi câu trả lời đều kèm mục **`📌 Căn cứ quy chế`** và các thẻ tài liệu tham khảo. Trên giao diện Web, bạn có thể **nhấn trực tiếp vào thẻ nguồn** để đọc nguyên văn đoạn quy chế gốc. |
| 📊 **Trình bày rõ ràng, dễ đối chiếu** | Tự động tổng hợp thành **bảng so sánh Markdown**, hiển thị mượt công thức tính điểm **KaTeX**, và nổi bật các lưu ý/điều kiện ngoại lệ quan trọng. |
| 🧠 **Tự kiểm tra & tìm bổ sung cho câu hỏi khó** | Khi bật chế độ **Agentic**, với các câu hỏi so sánh nhiều ngành hoặc hỏi nhiều ý cùng lúc, trợ lý tự đánh giá xem câu trả lời đã đầy đủ chưa và tự tra cứu bổ sung (tối đa 3 lượt) để không bỏ sót thông tin. |
| 🎙️ **Đàm thoại bằng giọng nói (Live Voice Chat)** | Hỗ trợ đặt câu hỏi trực tiếp bằng micro trên trình duyệt (tương thích Chrome, Edge, Safari và Firefox), tích hợp lọc tạp âm để nhận diện tiếng Việt chuẩn xác. |
| 🖥️ **Giao diện Web hiện đại & Terminal gọn nhẹ** | **Web UI** hiển thị chữ theo thời gian thực (streaming), hỗ trợ chế độ **Sáng / Tối**, tìm kiếm trong đoạn chat (`Ctrl+F`), ghim & quản lý lịch sử hội thoại. **CLI** đẹp mắt dành cho người thích thao tác nhanh trên Terminal. |
| 🛡️ **An toàn & trung thực** | Tự động nhận diện các câu hỏi ngoài phạm vi UET để từ chối lịch sự ngay lập tức; khi thiếu thông tin sẽ hướng dẫn liên hệ đúng phòng ban chức năng của Trường. |

---

## 📚 Phạm vi kiến thức & Chủ đề hỗ trợ

UET Chatbot tổng hợp dữ liệu từ các đơn vị, cổng thông tin và văn bản chính thống của VNU-UET:

| Nhóm chủ đề | Nội dung bạn có thể tra cứu |
| :--- | :--- |
| ⚖️ **Quy chế đào tạo & Học vụ chung** | Đăng ký học phần, rút bớt học phần, học lại, học cải thiện điểm, cảnh báo học tập, buộc thôi học, hoãn thi/vắng thi, bảo lưu, chuẩn đầu ra ngoại ngữ, điều kiện & xếp loại tốt nghiệp. |
| 🏆 **Học phí & Học bổng** | Mức học phí các hệ Chuẩn / Chất lượng cao, điều kiện xét học bổng khuyến khích học tập (Khá, Giỏi, Xuất sắc), thang điểm GPA và điểm rèn luyện (ĐRL), chính sách miễn giảm học phí. |
| 🎯 **Tuyển sinh Đại học VNU-UET** | Điểm chuẩn các năm, mã ngành, tổ hợp xét tuyển, phương thức xét tuyển, chỉ tiêu và thông tin chung về các chương trình đào tạo. |
| 🎓 **Chương trình đào tạo 7 Khoa / Viện** | Thông tin đào tạo, bộ môn, phòng thí nghiệm, đối tác, điều kiện làm khóa luận tốt nghiệp & bảo vệ sớm thuộc: **FIT** (Công nghệ Thông tin), **FET** (Điện tử Viễn thông), **FEMA** (Cơ học Kỹ thuật & Tự động hóa), **FEPN** (Vật lý Kỹ thuật & Công nghệ Nano), **FAT** (Công nghệ Nông nghiệp), **IAI** (Viện Trí tuệ Nhân tạo), **SAE** (Viện Công nghệ Hàng không Vũ trụ). |
| 🏢 **Hỗ trợ & Đời sống sinh viên** | Địa chỉ và chức năng các phòng ban (**Phòng Đào tạo 105-E3**, **Phòng Công tác sinh viên 107-G2**), thủ tục hành chính, Cẩm nang sức khỏe tinh thần UET, đường dây nóng, câu lạc bộ và thành tích sinh viên. |

---

## 💡 Gợi ý câu hỏi mẫu & Mẹo hỏi hiệu quả

### Một số câu hỏi bạn có thể thử ngay
- **Học bổng & Điểm số:** *"Điều kiện để nhận học bổng khuyến khích học tập loại Giỏi và Xuất sắc tại UET là gì?"*
- **Tình huống thực tế (khẩu ngữ):** *"Mình bị GPA kỳ này dưới 1.8 và rớt 1 môn thì có bị cảnh báo học vụ hay mất học bổng không?"*
- **Thủ tục học vụ:** *"Sinh viên vắng thi có lý do chính đáng hoặc xin hoãn thi cần làm những thủ tục gì?"*
- **Chương trình đào tạo:** *"Điều kiện để sinh viên K67, K68 ngành Trí tuệ nhân tạo được làm khóa luận tốt nghiệp bảo vệ sớm?"*
- **So sánh nhiều ý (phát huy tối đa chế độ Agentic):** *"So sánh điểm chuẩn và chuẩn đầu ra giữa ngành Công nghệ thông tin và Khoa học máy tính tại UET?"*
- **Hỗ trợ sinh viên:** *"Phòng Đào tạo (105-E3) và Phòng Công tác sinh viên (107-G2) tiếp nhận những thủ tục nào?"*

### Mẹo để nhận câu trả lời chính xác nhất
1. **Nêu rõ bối cảnh nếu quy định khác nhau theo nhóm:** Bổ sung **khóa học** *(K67, K68, K69...)*, **tên ngành**, **hệ đào tạo** *(Chuẩn hay Chất lượng cao)* hoặc **năm tuyển sinh** *(2024, 2025...)* khi hỏi về học phí, điểm chuẩn hay chương trình đào tạo.
2. **Kiểm tra nguồn đính kèm:** Với các mốc thời gian hoặc điều kiện quan trọng (xét tốt nghiệp, hoãn thi, học bổng), hãy bấm vào thẻ tài liệu tham khảo ngay dưới câu trả lời để đối chiếu nguyên văn.
3. **Tách phiên chat theo chủ đề:** Dùng nút **Cuộc trò chuyện mới** trên thanh bên để dễ tìm lại lịch sử tra cứu sau này.

---

## ⚙️ Hệ thống hoạt động như thế nào?

<div align="center">
  <img src="docs/images/pipeline_v3_overview.png" alt="Sơ đồ tổng quan cách hoạt động của UET Chatbot v3.0" width="95%" />
  <br />
  <sub><em>Sơ đồ luồng xử lý của hệ thống UET Chatbot v3.0</em></sub>
</div>

<br />

Khi bạn gửi một câu hỏi, UET Chatbot xử lý qua **4 bước tự động** trong vài giây:

1. **Tiếp nhận & Phân loại câu hỏi:** Kiểm tra xem câu hỏi có thuộc phạm vi của VNU-UET hay không. Nếu là lời chào hoặc chủ đề ngoài phạm vi (như thời tiết, trường đại học khác), hệ thống phản hồi thân thiện ngay lập tức.
2. **Tìm kiếm đa chiều trên kho văn bản UET:** Kết hợp đồng thời 3 lớp tìm kiếm — **khớp từ khóa chính xác** (mã môn, mã ngành, số quyết định), **hiểu ngữ nghĩa câu hỏi**, và **mạng lưới liên kết quy chế** (hiểu khẩu ngữ sinh viên & điều khoản liên quan), sau đó chọn lọc và mở rộng trọn bảng biểu cần thiết.
3. **Tổng hợp câu trả lời có căn cứ:** Soạn câu trả lời đi thẳng vào trọng tâm, lập bảng so sánh nếu có nhiều tiêu chí và tự động trích dẫn tên tài liệu quy chế gốc.
4. **Tự kiểm tra độ đầy đủ *(chế độ Agentic)*:** Đối chiếu câu trả lời vừa tạo với câu hỏi gốc. Nếu phát hiện còn thiếu một vế so sánh hoặc thiếu số liệu quan trọng, hệ thống tự động tìm kiếm bổ sung và hoàn thiện câu trả lời trước khi hiển thị cho bạn.

---

## 📊 Độ chính xác & Độ tin cậy

Hệ thống đã được kiểm thử bài bản trên bộ **100 câu hỏi học vụ thực tế của sinh viên VNU-UET** (trải đều các Khoa/Viện, câu hỏi số liệu, liệt kê, quy trình, so sánh và câu hỏi ngoài phạm vi):

| Tiêu chí người dùng quan tâm | Kết quả đạt được | Ý nghĩa thực tế |
| :--- | :---: | :--- |
| **Độ trung thực số liệu** | **98,25%** | Hạn chế tối đa tình trạng sai lệch con số GPA, tín chỉ, năm học, mã ngành hay mức điểm chuẩn. |
| **Chất lượng câu trả lời tổng thể** | **95,39%** | Đạt **4,90 / 5** về độ bám sát văn bản quy chế và **4,94 / 5** về mức độ trả lời đúng trọng tâm câu hỏi. |
| **Tìm đúng văn bản quy chế gốc** | **92,71%** | Tài liệu gốc chứa đáp án xuất hiện ngay trong nhóm kết quả đầu tiên để bạn dễ đối chiếu. |
| **An toàn ngoài phạm vi (OOD)** | **100%** | Từ chối đúng toàn bộ câu hỏi ngoài phạm vi UET và **0%** từ chối nhầm các câu hỏi hợp lệ của sinh viên. |

---

## 🚀 Hướng dẫn cài đặt & sử dụng nhanh

> **Lưu ý thân thiện:** Giao diện Web đã được đóng gói sẵn bên trong dự án, bạn **chỉ cần cài Python 3.11+** (không cần cài đặt Node.js hay công cụ lập trình giao diện phức tạp).

### Chuẩn bị trước khi chạy
1. **Python 3.11 trở lên** ([Tải Python tại đây](https://www.python.org/downloads/)).
2. **Khóa API của ít nhất 1 dịch vụ AI** — khuyến nghị **OpenRouter** *(hoặc Groq, Google Gemini, SambaNova)*. Nếu muốn dùng tính năng **Hỏi bằng giọng nói (Live Voice Chat)**, bạn cần thêm `GROQ_API_KEY`.
3. **Dữ liệu tri thức & mô hình cục bộ:** Do dung lượng lớn, các thư mục `database/` (kho dữ liệu đã lập chỉ mục) và `weights/` (mô hình nhúng & xếp hạng cục bộ `bge-m3`, `jina-reranker-v2-base-multilingual`) không lưu trực tiếp trên Git. Hãy đặt hai thư mục này vào gốc dự án từ gói phát hành của nhóm (hoặc xem mục *Quản trị dữ liệu* bên dưới nếu muốn tự nạp lại từ văn bản).

### Bước 1: Tải dự án về máy

```bash
git clone https://github.com/PhiDuongDat26072006/UETChatbot.git
cd UETChatbot
```

### Bước 2: Tạo môi trường ảo và cài đặt thư viện

**Trên Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Trên macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 3: Cấu hình khóa API

1. Sao chép file mẫu `.env_example` và đổi tên thành `.env`.
2. Mở file `.env` và điền khóa API bạn đang sử dụng:

```env
OPENROUTER_API_KEY="sk-or-v1-..."
GROQ_API_KEY="gsk_..."          # Cần thiết nếu bạn dùng tính năng hỏi bằng giọng nói (Voice Chat)
GEMINI_API_KEY=""               # Tùy chọn dự phòng
SAMBANOVA_API_KEY=""            # Tùy chọn dự phòng

HOST=127.0.0.1
PORT=8000
```

### Bước 4: Khởi chạy và bắt đầu sử dụng

#### Cách 1: Dùng trên Giao diện Web *(Khuyên dùng)*

```bash
python main.py --run --web
```

- Khi hệ thống khởi động xong (lần đầu sẽ mất khoảng 15–30 giây để làm nóng mô hình), trình duyệt sẽ **tự động mở** tại địa chỉ: **`http://127.0.0.1:8000`**.
- Nhấn `Ctrl + C` tại cửa sổ dòng lệnh khi muốn tắt ứng dụng.

#### Tùy chọn chế độ thông minh theo nhu cầu

| Mục đích sử dụng | Câu lệnh khởi chạy | Đặc điểm |
| :--- | :--- | :--- |
| **Tra cứu nhanh hàng ngày** *(Mặc định)* | `python main.py --run --web` | Phản hồi nhanh, phù hợp cho hầu hết câu hỏi học vụ đơn lẻ. |
| **Hiểu sâu khẩu ngữ & liên kết quy chế** | `python main.py --run --web --graph` | Bật thêm Đồ thị tri thức (LightRAG) giúp nối các điều khoản liên quan. |
| **Câu hỏi phức tạp, so sánh nhiều ngành** | `python main.py --run --web --agentic` | Tự kiểm tra độ đầy đủ của câu trả lời và tìm bổ sung nếu thiếu ý. |
| **Trải nghiệm toàn diện nhất** | `python main.py --run --web --graph --agentic` | Kết hợp cả Đồ thị tri thức và cơ chế tự kiểm tra – tìm bổ sung. |
| **Đổi nhanh nhà cung cấp AI / đổi cổng** | `python main.py --run --web --llm groq --port 8080` | Chuyển nhanh giữa `openrouter`, `groq`, `gemini`, `sambanova`, `custom_api` mà không cần sửa file cấu hình. |

#### Cách 2: Dùng trực tiếp trên Terminal (CLI)

Nếu bạn thích thao tác gọn nhẹ không cần mở trình duyệt:

```bash
python main.py --run --cli
```
*(Có thể thêm `--graph` hoặc `--agentic` tương tự bản Web.)*

Trong giao diện Terminal, bạn có thể nhập các lệnh tiện ích:
- `stats` — Xem thống kê kho tri thức và mô hình đang chạy.
- `clear` — Xóa màn hình và bắt đầu phiên trò chuyện mới.
- `help` — Xem hướng dẫn nhanh các lệnh.
- `exit` — Thoát chương trình.

---

## 🖱️ Hướng dẫn thao tác nhanh trên Giao diện Web

- **Bắt đầu nhanh:** Chọn ngay 1 trong **6 thẻ chủ đề gợi ý** trên màn hình chào mừng *(Đăng ký học phần, Chương trình đào tạo, Lịch học & lịch thi, Quy chế sinh viên, Học phí & học bổng, Thông tin phòng ban)* hoặc nhập câu hỏi bất kỳ vào ô chat.
- **Xem văn bản gốc:** Nhấn vào thẻ nguồn trích dẫn phía dưới câu trả lời để mở cửa sổ xem chi tiết đoạn quy chế liên quan.
- **Hỏi bằng giọng nói:** Nhấn biểu tượng micro trong khung nhập liệu để đọc câu hỏi bằng tiếng Việt.
- **Quản lý lịch sử trò chuyện:** Tạo hội thoại mới, tìm kiếm hội thoại trên thanh bên, nhấn nút menu (`⋮`) để **Ghim**, **Đổi tên** hoặc **Xóa** cuộc trò chuyện.
- **Phím tắt hữu ích:**
  - `Enter` — Gửi câu hỏi (`Shift + Enter` để xuống dòng).
  - `Ctrl + F` — Tìm kiếm từ khóa ngay bên trong cuộc trò chuyện hiện tại.
  - `Ctrl + B` — Thu gọn hoặc mở rộng thanh bên (Sidebar).
  - Biểu tượng **🌙 / ☀️** — Chuyển đổi nhanh giữa giao diện Sáng và Tối.

---

<details>
<summary><strong>🗂️ Dành cho quản trị viên dữ liệu: Kiểm tra & cập nhật văn bản quy chế mới</strong></summary>

<br />

Khi Nhà trường ban hành quy chế hoặc thông báo tuyển sinh mới, người quản trị có thể kiểm tra tình trạng kho tri thức và cập nhật dữ liệu bằng các lệnh có sẵn:

**Xem thống kê trạng thái dữ liệu hiện tại:**
```bash
python main.py --ingest --status
```

**Nạp và lập chỉ mục lại toàn bộ dữ liệu (4 bước tuần tự):**
```bash
# Bước 1: Phân đoạn văn bản & tạo cơ sở dữ liệu Vector (ChromaDB)
python main.py --ingest --from processed --to vectordb --clear

# Bước 2: Tạo chỉ mục tìm kiếm từ khóa (BM25)
python main.py --ingest --from chunked --to indexed_data --clear

# Bước 3: Cập nhật Đồ thị tri thức (LightRAG Knowledge Graph)
python main.py --ingest --from processed --to lightrag

# Bước 4: Đồng bộ cầu nối Đồ thị với kho đoạn văn bản
python main.py --ingest --from chunked --to graph_data --clear
```

*(Các tham số cấu hình chi tiết có thể điều chỉnh trong file [config.yaml](config.yaml).)*

</details>

---

## ❓ Câu hỏi thường gặp (FAQ)

<details>
<summary><strong>1. Tại sao lần đầu khởi chạy Web lại cần chờ khoảng 15–30 giây trước khi trình duyệt mở?</strong></summary>

Khi khởi động, hệ thống tự động nạp sẵn kho tri thức và chạy bước làm nóng mô hình (Cold-Start Warmup) vào bộ nhớ. Nhờ đó, ngay từ câu hỏi đầu tiên của bạn, trợ lý sẽ phản hồi mượt mà mà không bị khựng.

</details>

<details>
<summary><strong>2. Tôi nhấn nút micro để hỏi bằng giọng nói nhưng không hoạt động?</strong></summary>

Hãy kiểm tra 2 điều sau:
1. Bạn đã bấm **Cho phép (Allow)** quyền truy cập Micro trên trình duyệt cho địa chỉ `http://127.0.0.1:8000`.
2. File `.env` đã có khóa `GROQ_API_KEY` hợp lệ (dùng để chuyển đổi giọng nói sang văn bản tiếng Việt trên các trình duyệt dùng bộ thu âm Whisper).

</details>

<details>
<summary><strong>3. Một nhà cung cấp AI bị hết hạn mức hoặc phản hồi chậm thì xử lý thế nào?</strong></summary>

Bạn có thể chuyển ngay sang nhà cung cấp dự phòng khi khởi chạy mà không cần sửa cấu hình, ví dụ:

```bash
python main.py --run --web --llm groq
# hoặc
python main.py --run --web --llm gemini
```

Chỉ cần đảm bảo API Key tương ứng đã được điền trong file `.env`.

</details>

<details>
<summary><strong>4. Chế độ Agentic (<code>--agentic</code>) báo gián đoạn dịch vụ thì sao?</strong></summary>

Chế độ `--agentic` sử dụng thêm dịch vụ mô hình quyết định JEV (cấu hình tại mục `jev.endpoint` trong `config.yaml`). Nếu máy chủ quyết định này tạm thời ngoại tuyến, bạn vẫn có thể sử dụng đầy đủ hệ thống ở chế độ tiêu chuẩn `python main.py --run --web` hoặc `--web --graph` mà không bị gián đoạn.

</details>

<details>
<summary><strong>5. Thông tin Chatbot trả lời có thay thế thông báo chính thức của Nhà trường không?</strong></summary>

**Không.** UET Chatbot là công cụ trợ lý thông minh giúp bạn tra cứu nhanh và tiết kiệm thời gian đọc văn bản. Đối với các quyết định học vụ quan trọng (xét tốt nghiệp, bảo lưu, kỷ luật, khiếu nại điểm, miễn giảm học phí...), bạn nên đối chiếu lại văn bản gốc được trích dẫn hoặc xác nhận trực tiếp với các phòng ban chức năng của Nhà trường.

</details>

---

## 🏢 Thông tin liên hệ hỗ trợ học vụ VNU-UET

Khi cần giải quyết thủ tục trực tiếp hoặc xác nhận văn bản chính thức, sinh viên vui lòng liên hệ:
- **Phòng Đào tạo (VNU-UET):** Phòng 105 – Nhà E3, 144 Xuân Thủy, Cầu Giấy, Hà Nội | Điện thoại: `024.3754.7865`
- **Phòng Công tác sinh viên:** Phòng 107 – Nhà G2, Trường Đại học Công nghệ – ĐHQGHN

---

<div align="center">

📄 Xem lịch sử cập nhật phiên bản tại [CHANGELOG.md](CHANGELOG.md) • ⚙️ Xem tùy chỉnh hệ thống tại [config.yaml](config.yaml)

<sub>Phát triển bởi sinh viên Khoa Công nghệ Thông tin (FIT) — Trường Đại học Công nghệ, ĐHQGHN (VNU-UET).</sub>

</div>
