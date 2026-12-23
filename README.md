# MatchLab — GitHub futbol tahmin motoru

Kişisel ve ticari olmayan maç analitiği projesi. Statik web arayüzü, Python modelleri,otomatik GitHub Pages yayını. Kod ve analizler Türkçe.

## 1. Kurulum (bir kez)

1. GitHub'da yeni, **Public** bir depo oluşturun (ör. `matchlab`); bu arşivi açın ve içeriğini, **gizli `.github` klasörü dahil**, deponun ana dizinine yükleyin. Git komut satırıyla yükleme tercih edilir. GitHub web yükleme arayüzünde gizli klasörü ayrıca oluşturmak gerekebilir.
2. [football-data.org](https://www.football-data.org/client/register) üzerinde ücretsiz API hesabı açın. API anahtarını yalnızca GitHub **Settings → Secrets and variables → Actions → New repository secret** bölümünde, isim olarak `FOOTBALL_DATA_TOKEN` ile kaydedin. Anahtarı dosyaya, HTML'ye, herkese açık repoya veya sohbete yazmayın.
3. GitHub depo ayarlarında **Settings → Pages → Build and deployment → Source → GitHub Actions** seçin.
4. **Actions → Update football forecasts and publish → Run workflow** düğmesine basın. Yeşil başarı durumunu bekleyin. Pages bağlantısı depo ayarlarında gösterilir.
5. Sonraki çalıştırmalar 6 saatte bir planlanır. GitHub Actions gecikebilir; 60 gün etkinlik olmayan herkese açık depolarda zamanlayıcı kapatılabilir. Bu olursa Actions'tan yeniden etkinleştirin. Ana dal `main` olmalıdır.

**Not:** API anahtarı olmadan yalnızca açık veriyle çalışır. Eylül 2026'dan sonra açık kaynakta eksik sonuçlar bulunduğundan güncel maçlar saklanır. Sitede gerçek tarihsel test sonuçları görülebilir. Mevcut sezon için API anahtarı 23 Aralık 2026 tarihinde canlı yayında başarıyla doğrulandı. API verileri GitHub Secret ile alınır; ham API verileri dağıtılmaz, siteye yalnızca kaynak bilgisi, maç kartları ve türetilmiş analizler eklenir.

## 2. Model kapsamı

- Ligler: Premier League, Bundesliga, La Liga, Serie A, Ligue 1, Primeira Liga, Eredivisie ve Championship (normal sezon).
- Eğitim: OpenFootball geçmiş skorları; güncel ve önceki sezon için, erişim varsa, Football-Data.org API.
- Bağımsız Poisson log-lineer hücum/savunma modeli, zaman ağırlığı (365 gün yarı ömür) ve L2 düzenlileştirme.
- Dixon–Coles: Poisson gol intensitelerine tahmin edilen düşük skor düzeltmesi. İki aşamalı fit, tam ortak MLE değildir.
- Elo + çok sınıflı lojistik: geçmiş sonuçlardan dinamik takım gücü.
- CatBoost: maçtan önce bilinen Elo, son 6 maç puan/gol ortalamaları, son 8 ilgili saha maçı, dinlenme ve rakibe göre Elo performans farkı. Sabit model hiperparametreleri ilk sürüm tercihidir; optimum olduğu iddia edilmez.
- Geçmiş doğrulama sezonunda log-loss optimizasyonuyla model ağırlıkları öğrenilir. Ağırlıklar ayrı test sezonunda sabit tutulur.
- Dixon–Coles koşullu skor matrisi birleşik 1X2 tahminlerine uyarlanır. Tüm 1X2 ve skor olasılıklarının toplamı 1'dir. Skor isabeti bağımsız geçmiş test sezonunda raporlanır.
- Her takvim ayının test modelleri önceki tarihlerde tamamlanan maçlarla eğitilir. Özellikler aynı tarih grubundaki maçlar tamamlanmadan hesaplanır. Her sezonun başında Elo kısmen ortalamaya çekilir.
- Lig frekanslı basit tahmin modeli karşılaştırma ölçütüdür. Log Loss, Brier, RPS, 1X2 isabeti ve birleşik model için ilk skor isabeti gösterilir.
- ELO ve gol beklentisi, sağlayıcı xG değeri değildir. Şut bazlı xG/xGA, doğrulanmış sakatlık, diziliş, PPDA ve taktik verileri için güvenilir, ek kota ve ücret riski yaratmayan kaynak doğrulanmadığından bu veriler dahil edilmez.
- Türkiye Süper Lig açık geçmiş veri kapsamı eksik, ücretsiz Football-Data.org kapsama listesinde mevcut değil; güncel tahmin verilmez. Diğer ligler ve kupa turnuvaları farklı kaynak veya model gerektirir.

## 3. Veri kalitesi ve sınırlamalar

- Kaynak durumu her lig için görünür. 2 günden eski çözümlenmemiş fikstür veya 28 günden eski en son sonuç varsa o ligin yeni tahminleri durdurulur. Ertelenen maçlar kaynağın durum kodu ile tanındığında bu kuraldan hariç tutulur.
- Bugün tamamlanan maçlar bir sonraki güne kadar modele dahil edilmez; böylece tarih granülerliğindeki kaynaklarda aynı gün sonuç sızıntısı önlenir.
- Kesin UTC başlangıç saati bilinmiyorsa aynı günkü maçlar gösterilmez. Güncel kaynak verileri olmadan ekranda boş durum gösterilir.
- Takımın en az beş bitmiş maç geçmişi yoksa tahmin üretilmez. Takım adı normalizasyonu yalnızca açık eş anlamlıları ve basit biçim değişikliklerini içerir; kaynaklar arası evrensel takım ID eşlemesi v2 işidir.
- 36 saatten eski veri çıktıları tarayıcıda gizlenir. Açık kaynak güncellemesi otomatik olsa bile asıl kaynak veri zamanında işlenmeyebilir.
- Geçmiş sezonlarda bazı skorlar eksiktir; kapsam tablosunda sayıları görünür. Test sonuçları yalnızca mevcut bitmiş maçları kapsar; seçilim yanlılığı olabilir. Test sezonundaki sonuçlar geçmişe dönük değerlendirmedir; gelecekteki doğruluğun garantisi değildir.
- API sağlayıcı şartları: [Football-Data.org](https://www.football-data.org/about). Veri sağlayıcı atfı site altbilgisindedir. Anahtar tek bir uygulama için kullanılmalıdır.
- GitHub Pages kişisel ve ticari olmayan kullanım içindir; [yayın sınırlamaları](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).

## 4. Bilimsel dayanaklar

- Dixon & Coles (1997), *Modelling Association Football Scores …*, DOI [10.1111/1467-9876.00065](https://doi.org/10.1111/1467-9876.00065).
- Hvattum & Arntzen (2010), *Using ELO ratings for match result prediction in association football*, [International Journal of Forecasting](https://ideas.repec.org/a/eee/intfor/v26yi3p460-470.html).
- Mead ve diğerleri (2023), *Expected goals in football: Improving model performance and demonstrating value*, [PLOS ONE](https://doi.org/10.1371/journal.pone.0282295).
- OpenFootball [CC0 kaynak](https://github.com/openfootball/football.json). Günlük JSON güncellemeleri, manuel güncellenebilen üst kaynağa bağımlıdır.
- [Football-Data.org ücretsiz kapsamı](https://www.football-data.org/coverage), [API istek limitleri](https://docs.football-data.org/general/v4/policies.html).
- StatsBomb Open Data: [araştırma verisi](https://github.com/hudl/open-data); sürekli güncel tüm liglerin akışı değildir. WhoScored: otomatik erişim izinleri doğrulanmadı, kullanılmadı.

## 5. Yerelde çalıştırma

Python 3.12 gerekir.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m engine.build
python -m http.server 8000 --directory site
```

Aç: http://localhost:8000. `python -m engine.build --leagues PL` ile bir lig test edilebilir. API anahtarı yoksa program anahtarsız çalışır. `--no-catboost` seçeneği hızlı araştırma için mevcut; resmî derlemede CatBoost kullanılır.

## 6. Dosyalar

- `engine/data.py`: açık ve resmî API bağdaştırıcıları, kalite kontrolleri.
- `engine/model.py`: model özellikleri, gol modelleri, Elo, CatBoost, backtesting.
- `engine/build.py`: veriyi otomatik alıp eğiten ve `site/data.json` oluşturup yayıma hazırlayan işlem.
- `site/index.html`: telefon/iPad uyumlu arayüz.
- `site/data.json`: gerçekten indirilmiş geçmiş maçlardan hesaplanmış ilk test çıktısı. Canlı tahmin yoksa nedeni belirtilir.
- `.github/workflows/publish.yml`: otomatik test, derleme, zamanlama ve GitHub Pages yayını.
- `tests/test_engine.py`: birim testleri.

## 7. V2 geçmiş maç testi

- Geçmiş test ekranı ayrı JSON dosyalarından lig, sezon, tarih ve takım seçtirir. Doğrulama sezonundan sonraki üç sezonun mevcut tamamlanmış maçları için arşiv oluşturulur. Önce tahmin gösterilir, gerçek skor ancak kullanıcı açarsa görünür; bütün seçili sezonun 1X2/ilk skor/Log Loss ölçümleri de gösterilir. Bu tarihsel yeniden üretimdir, o tarihte gerçekten yayımlanmış tahmin değildir.
- Championship normal sezonu kullanılır; playoff maçları aynı takım eşleşmesi tekrarına neden olduğundan dışarıda bırakılır. Mevcut Football-Data.org ücretsiz 10 istek/dakika sınırı korunur.
- Ek aylık kredi kotası olan API veya ücretli hizmet eklenmemiştir. Şut bazlı xG/xGA, teyitli sakatlık ve taktiksel veriler gelecekte uygun, izinli ücretsiz kaynak doğrulandığında değerlendirilebilir.
