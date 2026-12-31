# NV ProjectLab — Smart Feedback Analyzer Pro

## Mənbə və kontekst
- Əsas sənəd: `docs/assignment.pdf` (NVPL-AI-01, 5 səhifə). Məktubda müddət göndərilmə anından 3 gün göstərilir; göndərilmə vaxtı məlum deyil.
- Təqdimat public GitHub repo + demo, yalnız rəsmi forma https://forms.gle/aVp1Zv1YsJ14sAgd7 vasitəsilə. Hələ təqdim edilməyib.
- Məqsəd ölçülmüş, müqayisə edilmiş və izah edilə bilən aspekt əsaslı rəy analizi qurmaqdır.

## Məcburi tələblər
1. Ümumi ton: positive / neutral / negative / mixed.
2. Qiymət, keyfiyyət, çatdırılma, xidmət aspektlərini və hər birinin tonunu müəyyən etmək.
3. Azərbaycan və ingilis dillərini dəstəkləmək.
4. 500+ rəylik CSV-ni toplu işləmək, nəticəni CSV / JSON kimi çıxarmaq.
5. Ən azı 60 rəyi özümüz əl ilə etiketləyib `data/test_labeled.csv` kimi saxlamaq.
6. Klassik və ya Hugging Face modelini LLM API ilə müqayisə etmək.
7. Macro-F1, confusion matrix, rəy başına gecikmə və xərc ölçmək.
8. Aşağı etimad üçün `uncertain` işarəsi vermək.
9. FastAPI `/analyze`, `/batch`, `/health` və qrafikli Streamlit və ya Gradio dashboard.
10. 10 səhv nümunəsini və səbəblərini təhlil etmək.

## Texniki və təqdimat şərtləri
- `eval.py` iki modelin metriklərini və xərc/gecikmə müqayisəsini çıxarmalıdır. Test məlumatı təlim və prompt sazlamasında istifadə olunmamalıdır.
- `requirements.txt`, seed, işə salma addımları, `.env.example`; real API açarları `.env` daxilində qalır və GitHub-a göndərilmir.
- README model seçimini, nəticə cədvəlini, məhdudiyyətləri və üç düşünmə sualını əhatə edir. Dashboard ekran görüntüləri və mənalı commit tarixçəsi tələb olunur.
- Düşünmə sualları: sarkazmın təsiri və azaldılması; dəqiqlik/sürət/xərc əsasında model seçimi; test balansı və obyektivliyi.
- Bonuslar: sarkazm aşkarlanması, cache, Docker, Hugging Face Spaces demo, rus dili, prompt versiyalarının müqayisəsi.
- Ballar: funksionallıq 25, ölçmə 20, model seçimi və xəta analizi 15, kod və arxitektura 15, düşünmə 15, README/təkrarlanabilirlik 10. 85–100 bal 0 AZN, 70–84 bal 30 AZN, 50–69 bal 50 AZN. Gecikmiş iş qiymətləndirilmir. AI istifadəsi icazəlidir, işi izah etmək lazımdır.

## Təklif olunan icra yolu
- Python, scikit-learn, LLM API, FastAPI, Streamlit. Bu seçimlər tövsiyədir, hələ təsdiqlənmiş implementasiya deyil.
- Etiket sxemini əvvəlcədən müəyyənləşdir, ayrıca inkişaf və toxunulmaz test dəstləri hazırla. Aspektləri və ümumi tonu ayrıca ölç, real ölçmələri saxla.
- LLM üçün real API açarı və xərc tələb oluna bilər. Açar və icra olmadan nəticə uydurma; çatışmazlığı açıq qeyd et.
- Stage 1 təsdiqlənib. Layihə daxilində rus dili də əsas tələbdir.
- Stage 2 tamamlanıb: 264 təlim, 48 inkişaf, 500 demo rəyi və 72 əl ilə etiketləmə yeri yaradılıb. Üç dil, aspekt çıxarışı, Unicode, LLM təkrar sorğusu və token uçotu yoxlanılıb.
- Test CSV-si hələ doldurulmayıb. Canlı LLM açarı mövcud deyil; provayder davranışı idarə olunan HTTP testləri ilə yoxlanılıb.
- Stage 3 tamamlanıb: qiymətləndirmə və pytest testləri hazırdır. `artifacts/evaluation.json` və `artifacts/predictions.csv` 48 inkişaf rəyi üzrə həqiqi klassik model nəticələrini saxlayır. Bunlar yekun test nəticələri deyil. Klassik etimad həddi inkişaf dəstində seçilib; LLM həddi canlı inkişaf ölçməsini gözləyir.
- Stage 4 tamamlanıb: FastAPI və Streamlit hazırdır. Pytest-də 42 test keçib. Brauzerdə 520 rəylik CSV işlənib, həm JSON, həm CSV nəticələrinin sətir sayı və sırası yoxlanılıb.
- Stage 5 tamamlanıb: README, 10 həqiqi inkişaf xətasının təhlili və üç ekran görüntüsü saxlanılıb. İki modelli ölçmə axını və token xərc hesabı yerli sınaq provayderi ilə yoxlanılıb. Yekun nəticələr əl ilə etiketlənmiş test dəstini və canlı LLM konfiqurasiyasını gözləyir. GitHub-a yayımlama, demo hostinqi və rəsmi təqdimat edilməyib.
- Pulsuz API üçün yekun hazırlıq: eval sorğuları arasında tənzimlənən fasilə, HTTP 429 üçün məhdud təkrar və ayrıca tarif/xərc hesabı hazırdır. 51 test keçib, Model A-nın inkişaf ölçməsi və açarsız dashboard işləyib. 72 boş test yerinin bölgüsü yoxlanılıb; əl ilə etiketlənmiş test və canlı LLM nəticələri hələ gözlənilir.
