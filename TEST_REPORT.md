# İlk model testi — 23 Aralık 2026

Ayrı doğrulama sezonu: 2023/24. Bağımsız test sezonu: 2024/25.

| Lig | Test maçları | 1X2 isabeti | Kesin skor isabeti | Log Loss | Frekans bazlı Log Loss |
|---|---:|---:|---:|---:|---:|
| Premier League | 380 | %53.2 | %11.1 | 0.989 | 1.080 |
| Bundesliga | 306 | %48.4 | %7.2 | 1.036 | 1.093 |
| La Liga | 380 | %55.8 | %14.5 | 0.974 | 1.071 |
| Serie A | 370 | %54.3 | %15.9 | 0.970 | 1.090 |
| Ligue 1 | 306 | %54.9 | %10.8 | 0.970 | 1.054 |

Toplam: 1742 gerçek maç; ağırlıklı 1X2 isabeti %53.4; ilk skor isabeti %12.1.

8 Python birim testi geçti; gerçek geçmiş verilerle beş lig derlemesi başarılı; JavaScript sözdizimi ve simüle edilmiş DOM ile üç arayüz görünümü ve maç kartı test edildi.
Tarayıcı ikilisinin bulunmaması ve indirme engeli nedeniyle gerçek tarayıcıda ekran boyutu testi tamamlanamadı.
Canlı Football-Data.org API çağrısı geçerli kullanıcının API anahtarı olmadan test edilmedi. OpenFootball 2026/27 kaynağındaki son bitmiş maçlar 20 Eylül 2026 tarihli; çok sayıda geçmiş fikstür sonucu eksik olduğu için yeni maç tahmini yayınlanmadı.
GitHub hesabı bağlantısı olmadan depo veya GitHub Pages yayını oluşturulmadı. Test sayıları gelecekteki tahminler için garanti değildir; Serie A test sezonunda 10 maç sonucu eksiktir.
