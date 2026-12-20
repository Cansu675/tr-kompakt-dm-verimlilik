# Ön Deneme (Sanity Check) Sonuçları

Türkçe metin sınıflandırmada küçük dil modellerinin verimliliği – Uygulamalı Sinir Ağları projesi.
Tarih: 20 Aralık 2026 · Ortam: Google Colab, NVIDIA T4 GPU · 1 epoch, LR 2e-5, SEED 42

## Klasör içeriği

| Dosya | Açıklama |
|---|---|
| `on_deneme_sonuclari.csv` | 8 denemenin (4 model × 2 veri seti) tüm ölçümleri, her satır bir deneme |
| `sonuclari_oku.py` | CSV'yi pandas ile okuyup özet tabloları yazdıran örnek kod |
| `On_Deneme_Sonuclari.docx` | Tablolar, gözlemler ve ekran görüntülerini içeren rapor |
| `ekran_goruntuleri/` | Colab çıktıları: `<veri>_<model>_a/b/c.png` (a: model yükleme, b: eğitim, c: gecikme/bellek) |

## SentiTurca (2 sınıf, MAX_LEN 128, batch 32, eğitim 5000 örnek)

| Ölçüt | BERTurk | DistilBERTurk | Multilingual MiniLM | Cosmos Small |
|---|---|---|---|---|
| Toplam / gömme / gövde+baş parametre | 110.6M / 25.0M / 85.6M | 68.1M / 25.0M / 43.1M | 117.7M / 96.2M / 21.4M | **29.5M / 16.6M / 12.9M** |
| Token uzunluğu (medyan / %90 / max) | 44 / 141 / 1331 | 44 / 141 / 1331 | 51 / 164 / 1435 | 42 / 133 / 1184 |
| Doğrulama Accuracy | **0.8232** | 0.7088 | 0.7087 | 0.7282 |
| Doğrulama Macro-F1 | **0.7790** | 0.4152 † | 0.4148 † | 0.4951 † |
| Eğitim süresi / tepe bellek | ~30 sn / 3099 MB | ~15 sn / 1728 MB | ~20 sn / 2236 MB | **~5 sn / 766 MB** |
| GPU batch=1 medyan / p95 | 39.44 / 67.03 ms * | 7.10 / 9.66 ms | 11.62 / 19.55 ms | **4.32 / 6.18 ms** |
| GPU batch=32 verim | 560 örnek/sn | 1104 örnek/sn | 1635 örnek/sn | **3462 örnek/sn** |
| Çıkarım belleği / disk | 1406 MB / 422 MB | 891 MB / 260 MB | 1412 MB / 449 MB | **414 MB / 113 MB** |
| CPU (1 çekirdek) batch=1 | 364.9 ms | 135.7 ms | 73.5 ms | **41.7 ms** |

## TTC-3600 (6 sınıf, MAX_LEN 256, batch 16, 2520 / 540 / 540)

| Ölçüt | BERTurk | DistilBERTurk | Multilingual MiniLM | Cosmos Small |
|---|---|---|---|---|
| Token uzunluğu (medyan / %90 / max) | 268 / 843 / 4398 | 268 / 843 / 4398 | 315 / 972 / 5396 | 244 / 750 / 4145 |
| Doğrulama Accuracy | **0.9407** | 0.9056 | 0.9148 | 0.7944 |
| Doğrulama Macro-F1 | **0.9402** | 0.9053 | 0.9136 | 0.7925 |
| Eğitim süresi / tepe bellek | ~29 sn / 3111 MB | ~22 sn / 1728 MB | ~16 sn / 2245 MB | **~10 sn / 770 MB** |
| GPU batch=1 medyan / p95 | 11.79 / 13.31 ms | 11.01 / 22.43 ms * | 12.05 / 56.85 ms * | **7.72 / 15.52 ms** |
| GPU batch=32 verim | 286 örnek/sn | 572 örnek/sn | 735 örnek/sn | **1612 örnek/sn** |
| Çıkarım belleği / disk | 1478 MB / 422 MB | 975 MB / 260 MB | 1459 MB / 449 MB | **476 MB / 113 MB** |
| CPU (1 çekirdek) batch=1 | 485.8 ms | 778.4 ms * | 140.0 ms | **125.8 ms** |

Kalın: en iyi değer · * şüpheli ölçüm, tekrar edilmeli · † model çoğunluk sınıfına çöktü (1 epoch yetersiz)

## Asıl deneyler için notlar

- Epoch sayısı artırılacak; küçük modeller için 5e-5 – 1e-4 öğrenme oranları denenecek.
- MAX_LEN: SentiTurca için 160–192, TTC-3600 için 512 veya baş+son kesme değerlendirilecek.
- Gecikme ölçümleri 500 tekrarla ve en az 3 kez yapılıp medyanı raporlanacak.
- CPU ölçümü, model diske kaydedilip CPU'ya temiz yüklenerek yapılmalı (GPU kernel hatası nedeniyle).
- TTC-3600 ham metin kaynağı: GitHub `denopas/TTC-3600` (`TTC-3600_Orj.rar`).
