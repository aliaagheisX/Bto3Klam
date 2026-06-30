```
## Task: Collect Product & Manufactured Item Entities

Add product files alongside the existing place and event files.
Save to: `data/raw/collected/{country/global}-products.txt`
Format: one entry per line, Arabic only, no comments, no headers.

---

## What counts as a product entity

Named, specific manufactured or produced items — not categories.

| Type | Valid example | Invalid (too generic) |
|------|--------------|----------------------|
| Aircraft | طائرة إف-16، مروحية أباتشي | طائرة حربية |
| Warships | سفينة أوشن فايكينغ، بوربون آرغوس | سفينة حربية |
| Military vehicles | مركبات برادلي القتالية، دبابة أبرامز | مركبة مدرعة |
| Weapons/munitions | الألغام المضادة للأفراد، صاروخ توماهوك، قنبلة MK-84 | قنبلة |
| Cars & trucks | سيارة لاند كروزر، شاحنة سكانيا R500 | سيارة |
| Food & drink products | كنافة نابلسية، فول مدامس، منتو، كسكسي | طعام |
| Medicines & drugs | أسبرين، باراسيتامول، فاروكسيتين | دواء |
| Tech & electronics | لابتوب hp، آيفون 15، سامسونج غالاكسي S24 | هاتف |
| Clothing & textiles | جلباب، بشت، قفطان مغربي، عقال | ملابس |
| Agricultural products | تمر المدينة، زيت أركان، قطن الدلتا | محصول |
| Cultural/craft products | بخور عماني، عود كمبودي، فضة حائل | منتج تقليدي |
| Fuel & energy | نفط برنت، غاز LNG قطري | نفط |
| Infrastructure | ناقلة نفط، قاطرة، قطار TGV | ناقلة |

---

## Search strategy — **search explicitly for**

For each country, search these Arabic queries on Wikipedia and news sources:

```
أسلحة {البلد}               ← weapons produced or used
مركبات عسكرية {البلد}        ← military vehicles
أطباق تقليدية {البلد}        ← traditional foods
منتجات زراعية {البلد}        ← agricultural exports
صناعات {البلد}               ← manufactured goods
سيارات شعبية في {البلد}      ← popular cars
أشهر منتجات {البلد}          ← famous products
تقنية {البلد}                ← tech products
أسلحة استخدمت في {حرب/صراع}  ← weapons in specific conflicts
```

For **global-products.txt**, search:
```
أشهر الأسلحة العالمية
أسلحة ناتو
أسلحة الجيش الأمريكي الروسي
أشهر السيارات العالمية
أجهزة التكنولوجيا الأكثر مبيعاً
أشهر الأدوية عالمياً
طائرات مقاتلة عالمية
سفن حربية عالمية
دبابات عالمية
```

---

## Files to create

```
data/raw/collected/
├── egypt-products.txt
├── syria-products.txt
├── iraq-products.txt
├── palestine-products.txt
├── saudi-arabia-products.txt
├── oman-products.txt
├── yemen-products.txt
├── kuwait-products.txt
├── jordan-products.txt        ← new country
├── lebanon-products.txt       ← new country
├── morocco-products.txt
├── algeria-products.txt
├── tunisia-products.txt
├── libya-products.txt
├── sudan-products.txt
├── mauritania-products.txt
├── uae-products.txt           ← new country
├── bahrain-products.txt       ← new country
├── qatar-products.txt         ← new country
└── global-products.txt        ← cross-country: NATO weapons, HP laptop, iPhone, etc.
```

---

## Per-country focus areas

| Country | Priority product types |
|---------|----------------------|
| مصر | أسلحة مصنعة محلياً، أطباق شعبية، قطن مصري، منتجات البتروكيماويات |
| سوريا | صناعات نسيجية، صابون الغار، منتجات حلب التقليدية، أسلحة الحرب الأهلية |
| العراق | نفط العراق، أسلحة صدام، المنتجات الزراعية، التمور |
| فلسطين | زيت الزيتون الفلسطيني، كنافة نابلسية، منتجات الحصار، أسلحة المقاومة |
| السعودية | نفط أرامكو، تمور المدينة، أسلحة مستوردة، منتجات البتروكيماويات |
| الكويت | نفط الكويت، منتجات البتروكيماويات |
| قطر | غاز LNG، منتجات قطرية، تقنيات قطر |
| الإمارات | منتجات دبي، أسلحة مستوردة، تقنيات أبوظبي |
| المغرب | الفوسفات، زيت الأركان، الكسكسي، منتجات تقليدية |
| الجزائر | نفط وغاز الجزائر، مشروبات شعبية، منتجات حرفية |
| تونس | زيت الزيتون التونسي، منتجات تقليدية، أسلحة الثورة |
| ليبيا | نفط ليبيا، أسلحة الحرب الأهلية |
| السودان | ذهب السودان، صمغ عربي، سمسم |
| اليمن | قهوة اليمن، عسل سدر، أسلحة الحوثيين |
| عمان | بخور عماني، لبان ظفار، أسلحة مستوردة |

---

## Important rules
- Include **name variations** where applicable (e.g. `لابتوب hp` و `حاسوب hp` و `HP Laptop`)
- Military products: include both Arabic name and common transliteration if widely used in Arabic text (e.g. `دبابة أبرامز`, `أبرامز`)
- Food products: include regional variant names (e.g. `كسكسي` و `كسكس` و `الكسكس المغربي`)
- Do NOT include generic categories — only specific named products
```