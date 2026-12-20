# CLAUDE.md – Türkçe Kompakt Dil Modelleri Verimlilik Projesi

Bu dosya, proje klasöründe çalışan Claude Code için bağlam notudur. Projede alınan kararları, teknik ayrıntıları ve dikkat edilmesi gereken noktaları içerir. Kullanıcıyla **Türkçe** konuş.

---

## 1. Proje Özeti

- **Ders:** Uygulamalı Sinir Ağları (Fırat Üniversitesi, Yazılım Mühendisliği) – grup projesi
- **Ders konusundaki tanım:** "Türkçe haber ve duygu analizi veri seti üzerinde farklı boyutlardaki önceden eğitilmiş dil modelleri aynı sınıflandırma problemi için uygulanacaktır."
- **Seçilen form:** **Form A** (`docs/Proje_Oneri_Formu_A_Multilingual_MiniLM.docx`)
- **Proje başlığı:** Türkçe Haber Sınıflandırma ve Duygu Analizinde Tek Dilli ve Çok Dilli Kompakt Dil Modellerinin Başarım, Çıkarım Süresi ve Bellek Tüketimi Açısından Verimlilik Analizi
- **Ana fikir:** Tam boyutlu ve kompakt dil modellerinin Macro-F1 başarımı ile gecikme, bellek ve disk kullanımı arasındaki ödünleşimi, iki görevde (haber kategorisi + duygu analizi) aynı protokolle karşılaştırmak.
- **Form A'nın özgün yönü:** Multilingual MiniLM'in Transformer gövdesi küçük (~21M), ama çok dilli kelime dağarcığı yüzünden gömme katmanı büyük (~96M). Bu sayede "küçük model" kavramının **parametre sayısıyla mı, işlem yüküyle mi** tanımlanması gerektiği sınanıyor.
- **Ekip:** Pelin ÖZTÜRK (yürütücü; veri, SVM, BERTurk), Grup Üyesi 2 (DistilBERTurk ve MiniLM ince ayarı), Grup Üyesi 3 (ölçümler, analiz, web arayüzü). Öğrenci numaraları formda `2105410XX` olarak bırakıldı ve henüz doldurulmadı.
- **Durum (Aralık 2026):** Öneri formu tamamlandı. Ön deneme not defteri hazır. Sunum yaklaşıyor.

---

## 2. Araştırma Soruları ve Hipotezler

- **AS1:** Kompakt modeller, BERTurk'e göre her iki görevde ne kadar Macro-F1 kaybediyor?
- **AS2:** Bu kayıp, haber sınıflandırma ve duygu analizi arasında farklı mı?
- **AS3:** Parametre azalması gecikme, bellek ve diske ne ölçüde yansıyor? MiniLM'in büyük gömme katmanı bu kazancı ne kadar sınırlıyor?
- **AS4:** GPU, CPU ve INT8 niceleme sonrasında hangi model Pareto açısından en uygun?

- **H1:** DistilBERTurk gecikmeyi yaklaşık yarıya indirir, Macro-F1 kaybı 2 puandan azdır.
- **H2:** Küçültmenin bedeli duygu analizinde haber sınıflandırmasından daha yüksektir.
- **H3:** MiniLM özellikle CPU'da BERTurk'ten hızlıdır, ama disk ve bellekte belirgin kazanç sağlamaz ve tek dilli modellerin gerisinde kalır.

---

## 3. Modeller

| Kısa ad (kodda) | Hugging Face adı | Katman / Gizli boyut | Parametre | Rolü |
|---|---|---|---|---|
| `svm` | – (TF-IDF 1-2 gram + LinearSVC) | – | – | Klasik referans |
| `berturk` | `dbmdz/bert-base-turkish-cased` | 12 / 768 | ≈110M (gömme ≈25M) | Tam boyutlu referans |
| `distilberturk` | `dbmdz/distilbert-base-turkish-cased` | 6 / 768 | ≈68M | Damıtılmış model |
| `mminilm` | `microsoft/Multilingual-MiniLM-L12-H384` | 12 / 384 | ≈117M (21M gövde + 96M gömme) | Çok dilli kompakt model |

**Kullanılmayacak model:** `microsoft/MiniLM-L12-H384-uncased`. Bu model İngilizcedir ve Türkçe için uygun değildir. `paraphrase-multilingual-MiniLM-L12-v2` de kullanılmayacak: bir cümle benzerliği modeli, sınıflandırma için değil.

### Multilingual MiniLM için ÖNEMLİ
- Bu checkpoint `BertModel` mimarisini `XLMRobertaTokenizer` ile birlikte kullanır. **`AutoTokenizer` çalışmaz.** Tokenizer şöyle yüklenmeli:
  ```python
  from transformers import XLMRobertaTokenizer
  tok = XLMRobertaTokenizer.from_pretrained("xlm-roberta-base")
  ```
- Kelime dağarcığı yaklaşık 250 bin token. Parametre sayısı raporlanırken **gömme ve Transformer gövdesi ayrı ayrı** verilmeli:
  ```python
  n_all = sum(p.numel() for p in model.parameters())
  n_emb = sum(p.numel() for n, p in model.named_parameters() if "embeddings" in n)
  ```

---

## 4. Veri Setleri

### TTC-3600 (haber kategorisi)
- Kılınç vd. (2017). 6 haber portalından toplanmış 3600 haber. **Tweet değildir**, tamamen haber metnidir.
- 6 sınıf, her biri 600 haber (tam dengeli): Ekonomi, Kültür-Sanat, Sağlık, Siyaset, Spor, Teknoloji.
- Hugging Face'te resmi bir sürümü yok. Zip olarak yükleniyor: her kategori için bir klasör, içinde `.txt` dosyaları. Klasör adı etiket olarak kullanılır. Kodlama UTF-8 olmayabilir, `cp1254` / `iso-8859-9` da denenmeli.
- **Bölme:** Tabakalı %70 / %15 / %15, `seed=42` ile **bir kez** bölünür. Tüm modeller aynı bölmeyi kullanır.
- Literatürdeki sonuçlar: RF + öznitelik seçimi %91,03 (orijinal makale), CNN + Word2Vec %93,3 (Acı ve Çırak, 2019).
- Azami dizi uzunluğu (max_len): ana deneylerde **256**. Ek deneyde en iyi iki model için 128/256/512 karşılaştırılacak.

### SentiTurca – film alt kümesi (duygu analizi)
- `load_dataset("turkish-nlp-suite/SentiTurca", "movies")` (Altınok, 2025). Beyazperde ve Sinefil'den derlenmiş film yorumları.
- 2 sınıf (olumlu/olumsuz). Resmi bölümler: 60.411 eğitim / 8.905 doğrulama / 8.934 test. **Resmi bölümler korunmalı.**
- TrGLUE benchmark'ının parçası. Veri kartında BERTurk için yaklaşık %87 doğruluk bildiriliyor.
- Sütun adları kodda otomatik bulunuyor (ilk string sütun = metin, diğeri = etiket). Sınıf dağılımı ayrıca kontrol edilmeli.
- max_len: **128**.

### Ön işleme kuralları
- HTML, URL ve tekrarlı sembol temizliği. Türkçe I/ı, İ/i dönüşümlerine dikkat.
- Cased modellerde harfler korunur.
- TF-IDF sözlüğü ve tüm istatistikler **yalnızca eğitim kümesinden** öğrenilir (veri sızıntısı olmamalı).

---

## 5. Eğitim Protokolü

- Kayıp: çapraz entropi. Optimizasyon: AdamW, `weight_decay=0.01`.
- Isınma: toplam adımların %10'u, ardından doğrusal sönümleme.
- Öğrenme oranı: her model için `{2e-5, 5e-5}` değerleri tek tohumla denenir, doğrulama Macro-F1'e göre en iyisi seçilir.
- Batch: TTC-3600 için 16, SentiTurca için 32.
- Epoch: TTC-3600 için en fazla 5, SentiTurca için en fazla 3. Erken durdurma: doğrulama Macro-F1 2 epoch iyileşmezse durur.
- Dropout %10. Eğitimde fp16 (karma hassasiyet).
- Tohumlar: TTC-3600'de 5, SentiTurca'da 3.
- Toplam son eğitim sayısı: 3 model × 5 tohum (TTC) + 3 model × 3 tohum (SentiTurca) = **24** (öğrenme oranı seçimi hariç).
- Donanım: Google Colab T4 (16 GB). CPU ölçümleri yerel bilgisayarda (i7, 16 GB).

### Bilinen sürüm sorunu (ÖNEMLİ)
Yeni Transformers sürümünde **`TrainingArguments(warmup_ratio=...)` kaldırıldı** (`TypeError: unexpected keyword argument 'warmup_ratio'`). Isınma adım sayısını elle hesaplayıp `warmup_steps` kullan:
```python
total_steps = math.ceil(len(train_ds) / BS) * EPOCHS
warmup = int(0.1 * total_steps)
TrainingArguments(..., warmup_steps=warmup, lr_scheduler_type="linear", ...)
```
Colab'daki `cudf` / `pyarrow` uyumsuzluk uyarısı zararsızdır, yok sayılabilir.

---

## 6. Değerlendirme

### Başarım
- **Birincil ölçüt: Macro-F1** (`f1_score(y, pred, average="macro")`).
- Ayrıca doğruluk, ağırlıklı F1, sınıf bazlı precision/recall (`classification_report`) ve karışıklık matrisi.
- Nihai sonuçlar **test kümesinde** alınır. Doğrulama kümesi yalnızca öğrenme oranı seçimi ve erken durdurma içindir.

### Verimlilik ölçüm protokolü
- Tekil gecikme (batch=1): medyan ve p95 (ms).
- Toplu işlem hacmi (batch=32): örnek/saniye.
- Tepe GPU belleği (`torch.cuda.max_memory_allocated`), CPU RAM (psutil RSS), disk boyutu (MB), parametre sayısı (gömme ve gövde ayrı).
- Her ölçümden önce 50 ısınma adımı. GPU'da zamanlamadan önce ve sonra `torch.cuda.synchronize()`. Yapılandırma başına en az 500 ölçüm.
- CPU ölçümleri iki senaryoda: tek iş parçacığı (`torch.set_num_threads(1)`) ve tüm çekirdekler.
- Girdiler sabit uzunluğa doldurulur (`padding="max_length"`). Tüm modeller aynı oturumda art arda ölçülür.
- Ek deney: en verimli iki modele `torch.ao.quantization.quantize_dynamic` ile INT8 niceleme, ardından CPU gecikmesi, disk boyutu ve başarım değişimi ölçülür.

### İstatistik
- Tohumlar üzerinden ortalama ± standart sapma.
- Model farkı: aynı test tahminleri üzerinde **McNemar testi**. Macro-F1 farkı için 1000 yeniden örneklemeli **bootstrap %95 güven aralığı**.
- **Wilcoxon testi kullanılmaz:** 5 tohumla elde edilebilecek en küçük p değeri 0,0625 olduğundan anlamlılık testi için uygun değildir.

### Hedef eşikler (Form A, Hedef 1–5)
- SVM: TTC-3600'de Macro-F1 ≥ %90, SentiTurca'da ≥ %80
- BERTurk: TTC-3600'de Macro-F1 ≥ %92, SentiTurca'da doğruluk ≈ %87 (±1)
- Web demosu (Gradio): CPU'da tekil örnek için < 100 ms

---

## 7. Klasör Yapısı

```
tr-kompakt-dm-verimlilik/
├── CLAUDE.md
├── README.md
├── data/        # TTC-3600 zip'i (SentiTurca HF'den iner)
├── notebooks/   # On_Deneme_Sanity_Check.ipynb ve deney not defterleri
├── results/     # CSV sonuç tabloları ve grafikler (Pareto vb.)
├── demo/        # Gradio arayüzü
└── docs/        # Proje öneri formları (A seçildi), sunum, rapor
```

Sonuçlar `results/` altında, her satırda şu sütunlarla CSV olarak tutulmalı: model, veri, tohum, lr, accuracy, macro_f1, gpu_lat_med_ms, gpu_lat_p95_ms, cpu_lat_med_ms, throughput, peak_mem_mb, disk_mb, params_total, params_emb.

---

## 8. Yapılacaklar (sunuma göre öncelik sırası)

1. **Ön denemeyi tamamla:** `notebooks/On_Deneme_Sanity_Check.ipynb`, 3 model × SentiTurca (fizibilite kanıtı).
2. **Verimlilik ölçümleri:** parametre dağılımı (gömme/gövde), disk, GPU/CPU gecikme. Eğitim gerektirmez. MiniLM bulgusu sunumun en güçlü slaytı olabilir.
3. **TF-IDF + SVM referans modeli** (GPU gerekmez).
4. **Küçültülmüş asıl deneyler:** TTC-3600'de tüm modeller ve birkaç tohum. SentiTurca'da önce tek tohum ve gerekirse alt küme. Sunumda "ön sonuç" olarak belirtilecek.
5. **Pareto grafiği:** x = gecikme, y = Macro-F1.
6. **Gradio demosu:** haber kategorisi ve duygu tahmini, güven skoru, çıkarım süresi.
7. Sunuma yetişmezse "devam eden çalışma" olarak anlatılacaklar: tohum tekrarları ve istatistiksel testler, INT8 niceleme, max_len ek deneyi, hata analizi.

---

## 9. Kaynakça (Form A'daki IEEE listesi – değiştirme, uydurma kaynak ekleme)

[1] Strubell vd., ACL 2019 – doi: 10.18653/v1/P19-1355
[2] Schwartz vd., "Green AI", Commun. ACM 2020 – doi: 10.1145/3381831
[3] Treviso vd., TACL 2023 (verimli NLP derlemesi) – doi: 10.1162/tacl_a_00577
[4] Schweter, BERTurk, Zenodo 2020 – doi: 10.5281/zenodo.3770924
[5] Türker vd., TabiBERT, arXiv 2025 – doi: 10.48550/arXiv.2512.23065
[6] Hinton vd., bilgi damıtma, arXiv 2015 – doi: 10.48550/arXiv.1503.02531
[7] Sanh vd., DistilBERT, arXiv 2019 – doi: 10.48550/arXiv.1910.01108
[8] Wang vd., MiniLM, NeurIPS 2020 – doi: 10.48550/arXiv.2002.10957
[9] Kesgin vd., küçük Türkçe BERT modelleri, arXiv 2023 – doi: 10.48550/arXiv.2307.14134
[10] Safaya vd., Mukayese, Findings ACL 2022 – doi: 10.18653/v1/2022.findings-acl.69
[11] Kılınç vd., TTC-3600, J. Inf. Sci. 2017 – doi: 10.1177/0165551515620551
[12] İnan Acı ve Çırak, Bilişim Teknolojileri Dergisi 2019 – doi: 10.17671/gazibtd.457917
[13] Duman Suna ve Kaynar, BBMD 2025 – doi: 10.54525/bbmd.1708770
[14] Altınok, TrGLUE ve SentiTurca, arXiv 2025 – doi: 10.48550/arXiv.2512.22100

**Not:** Arkadaşın ilk raporundaki "Yıldırım & Yıldız 2022, Bilişim Teknolojileri Dergisi" kaynağı **bulunamadı, muhtemelen uydurma**, kullanılmayacak. Çöltekin kaynağı da künyesi karışık olduğu için çıkarıldı. Yeni kaynak eklenecekse künyesi ve DOI'si mutlaka doğrulanmalı.
