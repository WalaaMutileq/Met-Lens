# Met Lens - a smart museum guide for The Metropolitan Museum of Art (English / العربية)
# Best model of the project: Attempt 4 = SigLIP 2 features + Keras head (test accuracy 0.922)

import os
os.environ["KERAS_BACKEND"] = "torch"   # the Keras head runs on PyTorch, no TensorFlow needed

import base64
import io
import re
import html
import random
from datetime import datetime, date

import numpy as np
import pandas as pd
import requests
import torch
import keras
import gradio as gr
from PIL import Image
from transformers import AutoModel, AutoProcessor

app_dir = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Models and data
# ---------------------------------------------------------------------------
class_names = ["Arms and Armor", "Asian Art", "Costume Institute", "Egyptian Art", "Greek and Roman Art"]
icons = {"Arms and Armor": "⚔️", "Asian Art": "🏯", "Costume Institute": "👗",
         "Egyptian Art": "🔺", "Greek and Roman Art": "🏛️"}
arabic_names = {"Arms and Armor": "الأسلحة والدروع", "Asian Art": "الفن الآسيوي", "Costume Institute": "معهد الأزياء",
                "Egyptian Art": "الفن المصري", "Greek and Roman Art": "الفن اليوناني والروماني"}

siglip_name = "google/siglip2-base-patch16-224"
siglip_processor = AutoProcessor.from_pretrained(siglip_name)
siglip_model = AutoModel.from_pretrained(siglip_name).eval()
siglip_head = keras.models.load_model(os.path.join(app_dir, "SigLIP2_head.keras"))
# The other two best models, only for comparison (the answer always comes from SigLIP 2)
convnext_model = keras.models.load_model(os.path.join(app_dir, "ConvNeXtTiny.keras"), compile=False)
efficientnet_model = keras.models.load_model(os.path.join(app_dir, "EfficientNetV2B0.keras"), compile=False)

artworks = pd.read_csv(os.path.join(app_dir, "artworks.csv"))
# Some titles are empty (we use the object name) and some have html codes such as <i> (we keep only the words)
artworks["Title"] = artworks["Title"].fillna(artworks["Object Name"]).fillna("Untitled").map(lambda t: re.sub("<[^>]+>", "", html.unescape(str(t))))
artwork_features = np.load(os.path.join(app_dir, "artwork_features.npy"))
artwork_unit = artwork_features / np.linalg.norm(artwork_features, axis=1, keepdims=True)
feedback_file = os.path.join(app_dir, "feedback.csv")


def text_features(texts):
    inputs = siglip_processor(text=texts, padding="max_length", max_length=64, return_tensors="pt")
    with torch.no_grad():
        f = siglip_model.get_text_features(**inputs)
    f = (f if torch.is_tensor(f) else f.pooler_output).numpy()
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def make_square(image):
    """Same idea as the notebook: pad to a square (no stretching), then resize to 224 x 224."""
    image = image.convert("RGB")
    side = max(image.size)
    square = Image.new("RGB", (side, side), (0, 0, 0))
    square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return square.resize((224, 224), Image.BOX)


def fit_heatmap(heatmap, image):
    """Resize the map to the photo and cut off the empty border that we added."""
    side = max(image.size)
    left, up = (side - image.width) // 2, (side - image.height) // 2
    heatmap = Image.fromarray(heatmap.astype("float32")).resize((side, side), Image.BICUBIC)
    heatmap = np.asarray(heatmap.crop((left, up, left + image.width, up + image.height)).resize((160, 160)))
    return np.clip(heatmap, 0, None) / (heatmap.max() + 1e-8) if heatmap.max() > 0 else np.zeros((160, 160))


def siglip_look(image):
    """SigLIP 2: returns the features, the 5 probabilities and the Grad-CAM map."""
    # 1. SigLIP 2 cuts the image into 14 x 14 = 196 patches
    pixels = siglip_processor(images=[np.asarray(make_square(image))], return_tensors="pt")["pixel_values"]
    patches = siglip_model.vision_model(pixel_values=pixels).last_hidden_state.detach().requires_grad_()
    features = siglip_model.vision_model.head(patches)

    # 2. The Keras head: probabilities of the 5 departments
    W, b = [torch.tensor(keras.ops.convert_to_numpy(w)) for w in siglip_head.layers[-1].weights]
    probabilities = torch.softmax(features @ W + b, dim=-1)[0]

    # 3. Grad-CAM: which patches push the winning department up?
    gradients = torch.autograd.grad(probabilities.max(), patches)[0][0]
    heatmap = torch.relu((patches[0] * gradients.mean(dim=0)).sum(dim=-1)).reshape(14, 14).detach().numpy()
    return features.detach().numpy(), probabilities.detach().numpy(), fit_heatmap(heatmap, image)


def keras_look(model, image):
    """ConvNeXtTiny or EfficientNetV2B0: returns the 5 probabilities and the Grad-CAM map."""
    x = torch.tensor(np.asarray(make_square(image), dtype="float32"))[None]

    # 1. The last feature maps (7 x 7) of the pretrained model
    with torch.no_grad():
        maps = model.layers[2](x, training=False)
    maps = maps.detach().requires_grad_()

    # 2. Pooling + Dense: probabilities of the 5 departments
    probabilities = model.get_layer("dense")(model.get_layer("pooling")(maps))[0]

    # 3. Grad-CAM: which areas push the winning department up?
    gradients = torch.autograd.grad(probabilities.max(), maps)[0]
    heatmap = torch.relu((maps[0] * gradients.mean(dim=(0, 1, 2))).sum(dim=-1)).detach().numpy()
    return probabilities.detach().numpy(), fit_heatmap(heatmap, image)


def to_data_url(image, kind):
    buffer = io.BytesIO()
    image.save(buffer, kind)
    return f"data:image/{kind.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


def model_card(name, accuracy, photo_url, probabilities, heatmap, lang):
    """One model: the photo with its Grad-CAM animation, then its 5 percentages."""
    t = T[lang]
    order = np.argsort(probabilities)[::-1]
    department, confidence = class_names[order[0]], probabilities[order[0]]
    is_main = name == "SigLIP 2"

    # Blue = low, red = high (the usual Grad-CAM colours)
    colours = np.stack([np.clip(1.5 - np.abs(4 * heatmap - c), 0, 1) for c in (3, 2, 1)], axis=-1) * 255

    # 5 layers: the strongest areas come first
    layers = ""
    limits = [1.01, 0.8, 0.6, 0.4, 0.2, 0]
    for k in range(5):
        inside = (heatmap < limits[k]) & (heatmap >= limits[k + 1])
        alpha = np.where(inside, 60 + 150 * heatmap, 0)
        layer = Image.fromarray(np.dstack([colours, alpha]).astype("uint8"), "RGBA")
        layers += f'<img class="cam-layer" style="animation-delay:{2 + k * 0.45:.2f}s" src="{to_data_url(layer, "PNG")}">'

    # A ring on the strongest point
    y, x = np.unravel_index(heatmap.argmax(), heatmap.shape)
    ring = f'<span class="cam-ring" style="left:{x / 1.6:.1f}%;top:{y / 1.6:.1f}%"></span>' if heatmap.max() > 0 else ""

    # The 5 departments, from the highest to the lowest
    bars = "".join(f'<div class="xrow"><span>{icons[class_names[i]]} {dept_name(class_names[i], lang)}</span><b>{probabilities[i]:.0%}</b>'
                   f'<div class="bar"><i style="width:{probabilities[i]:.0%}"></i></div></div>' for i in order)

    return f"""
<div class="mcard{' chosen' if is_main else ''}">
  <div class="mhead"><b dir="ltr">{name}</b><span>{t["cam_test"]} {accuracy:.1%}</span></div>
  <div class="mrole">{t["cam_main"] if is_main else t["cam_other"]}</div>
  <div class="cam-play wait">
    <div class="cam-photo" dir="ltr">
      <img class="cam-base" alt="" src="{photo_url}">
      <div class="cam-map">{layers}{ring}</div>
      <div class="cam-scan"></div>
    </div>
    <div class="cam-answer">{icons[department]} {dept_name(department, lang)} · {confidence:.0%}</div>
  </div>
  <div class="mbars">{bars}</div>
</div>"""


def grad_cam_html(image, looks, lang):
    """The 3 models side by side. looks = {model name: (probabilities, heatmap)}"""
    t = T[lang]
    photo = image.convert("RGB")
    photo.thumbnail((700, 700))
    photo_url = to_data_url(photo, "JPEG")
    accuracy = {"SigLIP 2": 0.922, "ConvNeXtTiny": 0.884, "EfficientNetV2B0": 0.868}
    cards = "".join(model_card(name, accuracy[name], photo_url, p, heatmap, lang) for name, (p, heatmap) in looks.items())
    return f"""
<div class="cam" dir="{direction(lang)}">
  <div class="cam-head"><h3>{t["cam_title"]}</h3>
    <button class="listen" onclick="this.closest('.cam').querySelectorAll('.cam-play').forEach(c => {{c.classList.remove('wait'); c.replaceWith(c.cloneNode(true));}})">{t["cam_again"]}</button></div>
  <div class="mgrid">{cards}</div>
  <div class="cam-slider"><span>{t["cam_photo"]}</span>
    <input type="range" min="0" max="100" value="100" aria-label="{t["cam_title"]}" oninput="this.closest('.cam').style.setProperty('--map', this.value / 100)">
    <span>{t["cam_map"]}</span></div>
  <p class="xnote">{t["cam_note"]}</p>
</div>"""


# ---------------------------------------------------------------------------
# Words in two languages
# ---------------------------------------------------------------------------
EN, AR = "English", "العربية"

T = {
    EN: dict(
        tagline="Your smart guide to The Metropolitan Museum of Art",
        sub="Show me a photo of an artwork and I will tell you its department, its story and where to find similar pieces.",
        s1="artworks", s2="departments", s3="test accuracy", s4="best of 10 models",
        tab1="📷 Identify", tab2="🔎 Search", tab3="🏛️ Explore", tab4="📊 About",
        photo="Upload or take a photo", link="...or paste an image link", go="✨ Identify the artwork",
        start="Upload a photo of an artwork to start the tour.",
        sure="I am confident this belongs to <b>{d}</b> ({p}).",
        torn="I am torn between <b>{a}</b> and <b>{b}</b>.", expert="How experts tell them apart:",
        unsure="I am not sure. This may not belong to any of the 5 departments. My best guess is <b>{d}</b> ({p}).",
        found="This exact artwork is in our collection:",
        noticed="What I noticed", facts="Its likely story (from similar pieces at The Met)",
        culture="Culture", period="Period", material="Material", where="See similar pieces",
        storage="Not on view", unknown="Not recorded", gallery="Gallery",
        story="Guide's story", listen="🔊 Listen",
        story_text="This piece most likely belongs to the {d} department. {s} Look closely and you can see {k1} and {k2}. {w}",
        story_similar="Similar works at The Met are mostly", story_c="{x} in culture", story_p="dated to {x}", story_m="made of {x}", story_and=" and ",
        story_where="You can see pieces like it in Gallery {g}.",
        story_storage="Most pieces like it are kept in storage, but you can see them online.",
        similar="Similar artworks at The Met", similar_pct="{p} similar",
        right="Was I right?", yes="👍 Yes", no="👎 No", which="If not, which department is it?",
        thanks="Thank you! Your answer was saved and will help improve the model. 🙏",
        need_photo="Please upload a photo or paste an image link.", bad_link="Could not open this link. Please use a direct link to an image.",
        first="Identify an artwork first.",
        query="Describe what you are looking for (English or Arabic)", query_ph="golden mask · samurai sword · قناع ذهبي · فستان أحمر",
        dept="Department", all_depts="All departments", search_go="Search the museum",
        search_hint="SigLIP 2 understands words and pictures together, in English and Arabic.",
        rooms="Choose a room", all_room="✨ All rooms", culture_f="Culture", all_cultures="All cultures",
        on_view="Only pieces on view", shuffle="🎲 Shuffle", showing="{n:,} artworks · showing 40", none="No artworks match these filters.",
        today="Artwork of the day", open_met="Open at The Met ↗",
        cam_title="Where did each model look?", cam_again="▶ Replay", cam_photo="Photo", cam_map="Map",
        cam_main="⭐ The answer comes from this model", cam_other="For comparison only", cam_test="Test accuracy",
        cam_note="Grad-CAM: red helped the model's answer most, blue helped least. The animation shows the final map, strongest areas first. The empty border we add around the photo is not shown.",
        tab5="🎮 Play", game_title="Odd One Out",
        game_rules="Three of these artworks come from the same department. <b>One is an intruder.</b> Can you find it? 10 rounds.",
        round_n="Round {k} of 10", find="Click the intruder", next_round="Next round ➜", new_game="🔄 New game",
        you="You", ai_name="AI (SigLIP 2)", streak="Streak",
        g_right="✅ Well done! The intruder is from <b>{d}</b>, the others are from <b>{o}</b>.",
        g_wrong="❌ Not this one. The intruder is from <b>{d}</b>, the others are from <b>{o}</b>.",
        g_ai="🤖 The AI picked {m}",
        g_ai_ok="the right one ✅", g_ai_bad="the wrong one ❌",
        g_end="🏁 Game over!", g_vs="You found <b>{u}/10</b> intruders · the AI found <b>{a}/10</b>.",
        g_win="You beat the AI! 🏆", g_lose="The AI won this time. 🤖", g_tie="It's a tie! 🤝",
        intruder="Intruder",
    ),
    AR: dict(
        tagline="مرشدك الذكي في متحف المتروبوليتان للفنون",
        sub="أرني صورة لقطعة فنية، وسأخبرك بقسمها وقصتها وأين تجد قطعًا مشابهة لها.",
        s1="قطعة فنية", s2="أقسام", s3="دقة الاختبار", s4="الأفضل من 10 نماذج",
        tab1="📷 تعرّف", tab2="🔎 ابحث", tab3="🏛️ استكشف", tab4="📊 عن المشروع",
        photo="ارفع صورة أو التقطها", link="...أو الصق رابط صورة", go="✨ تعرّف على القطعة",
        start="ارفع صورة لقطعة فنية لتبدأ الجولة.",
        sure="أنا واثق أن هذه القطعة من <b>{d}</b> ({p}).",
        torn="أنا متردد بين <b>{a}</b> و<b>{b}</b>.", expert="كيف يفرّق الخبراء بينهما:",
        unsure="لست متأكدًا. قد لا تنتمي هذه الصورة لأي من الأقسام الخمسة. أفضل تخمين: <b>{d}</b> ({p}).",
        found="هذه القطعة نفسها موجودة في مجموعتنا:",
        noticed="ماذا لاحظت في الصورة", facts="قصتها المرجّحة (من قطع مشابهة في المتحف)",
        culture="الحضارة", period="الفترة", material="المادة", where="أين ترى قطعًا مشابهة",
        storage="غير معروضة", unknown="غير مسجّل", gallery="القاعة",
        story="قصة المرشد", listen="🔊 استمع",
        story_text="على الأرجح تنتمي هذه القطعة إلى قسم {d}. {s} انظر جيدًا وسترى {k1} و{k2}. {w}",
        story_similar="القطع المشابهة لها في المتحف غالبًا", story_c="من حضارة {x}", story_p="من فترة {x}", story_m="مصنوعة من {x}", story_and=" و",
        story_where="يمكنك مشاهدة قطع مثلها في القاعة {g}.",
        story_storage="معظم القطع المشابهة محفوظة في المخازن، لكن يمكنك مشاهدتها على الإنترنت.",
        similar="قطع مشابهة في المتحف", similar_pct="تشابه {p}",
        right="هل كانت إجابتي صحيحة؟", yes="👍 نعم", no="👎 لا", which="إذا لا، ما هو القسم الصحيح؟",
        thanks="شكرًا لك! تم حفظ إجابتك وستساعد في تحسين النموذج. 🙏",
        need_photo="من فضلك ارفع صورة أو الصق رابط صورة.", bad_link="لم أستطع فتح هذا الرابط. استخدم رابطًا مباشرًا لصورة.",
        first="تعرّف على قطعة أولًا.",
        query="صف ما تبحث عنه (بالعربي أو الإنجليزي)", query_ph="قناع ذهبي · سيف ساموراي · مزهرية زرقاء · golden mask",
        dept="القسم", all_depts="كل الأقسام", search_go="ابحث في المتحف",
        search_hint="نموذج SigLIP 2 يفهم الكلمات والصور معًا، بالعربي والإنجليزي.",
        rooms="اختر قاعة", all_room="✨ كل القاعات", culture_f="الحضارة", all_cultures="كل الحضارات",
        on_view="القطع المعروضة فقط", shuffle="🎲 خلط", showing="{n:,} قطعة · عرض 40", none="لا توجد قطع بهذه الاختيارات.",
        today="قطعة اليوم", open_met="افتحها في موقع المتحف ↗",
        cam_title="أين نظر كل نموذج؟", cam_again="▶ إعادة", cam_photo="الصورة", cam_map="الخريطة",
        cam_main="⭐ الإجابة من هذا النموذج", cam_other="للمقارنة فقط", cam_test="دقة الاختبار",
        cam_note="خريطة Grad-CAM: الأحمر ساعد النموذج في إجابته أكثر، والأزرق أقل. الحركة تعرض الخريطة النهائية من الأقوى إلى الأضعف. الإطار الفارغ الذي نضيفه حول الصورة لا يظهر هنا.",
        tab5="🎮 العب", game_title="الدخيل",
        game_rules="ثلاث من هذه القطع من نفس القسم، <b>وواحدة دخيلة</b>. هل تستطيع أن تجدها؟ 10 جولات.",
        round_n="الجولة {k} من 10", find="اضغط على القطعة الدخيلة", next_round="الجولة التالية ➜", new_game="🔄 لعبة جديدة",
        you="أنت", ai_name="الذكاء الاصطناعي (SigLIP 2)", streak="متتالية",
        g_right="✅ أحسنت! الدخيلة من <b>{d}</b>، والباقي من <b>{o}</b>.",
        g_wrong="❌ ليست هذه. الدخيلة من <b>{d}</b>، والباقي من <b>{o}</b>.",
        g_ai="🤖 الذكاء الاصطناعي اختار {m}",
        g_ai_ok="الصحيحة ✅", g_ai_bad="قطعة خاطئة ❌",
        g_end="🏁 انتهت اللعبة!", g_vs="أنت وجدت <b>{u}/10</b> · والذكاء الاصطناعي وجد <b>{a}/10</b>.",
        g_win="غلبت الذكاء الاصطناعي! 🏆", g_lose="الذكاء الاصطناعي فاز هذه المرة. 🤖", g_tie="تعادل! 🤝",
        intruder="الدخيلة",
    ),
}


def dept_name(department, lang):
    return arabic_names[department] if lang == AR else department


# Visual clues SigLIP 2 can "see" (English, Arabic), grouped by department
clue_groups = {
    "Egyptian Art": [("hieroglyphs", "كتابة هيروغليفية"), ("a carved stone relief", "نقش بارز على حجر"),
                     ("a mummy or coffin", "مومياء أو تابوت"), ("blue faience", "خزف أزرق مصري"), ("a scarab", "جعران"),
                     ("papyrus", "ورق البردي"), ("a pharaoh statue", "تمثال فرعون"), ("an amulet", "تميمة"),
                     ("limestone", "حجر جيري"), ("a cartouche with a king's name", "خرطوش باسم ملك")],
    "Greek and Roman Art": [("a marble statue", "تمثال رخامي"), ("a Greek vase with black figures", "إناء يوناني برسوم سوداء"),
                            ("a red-figure vase", "إناء برسوم حمراء"), ("a bronze figure", "تمثال برونزي"),
                            ("a Roman portrait head", "رأس روماني منحوت"), ("a mosaic", "فسيفساء"), ("an ancient coin", "عملة قديمة"),
                            ("Greek letters", "حروف يونانية"), ("a terracotta figure", "تمثال من الطين المحروق"), ("a column", "عمود")],
    "Arms and Armor": [("a sword", "سيف"), ("a dagger", "خنجر"), ("a helmet", "خوذة"), ("a suit of armor", "درع كامل"),
                       ("a shield", "ترس"), ("a gun or pistol", "بندقية أو مسدس"), ("an arrow or spear", "سهم أو رمح"),
                       ("a Japanese sword guard", "واقي سيف ياباني"), ("chain mail", "درع زرد"), ("a horse saddle", "سرج حصان")],
    "Asian Art": [("a porcelain vase", "مزهرية من البورسلين"), ("blue and white porcelain", "خزف أزرق وأبيض"),
                  ("a Chinese painting", "لوحة صينية"), ("calligraphy", "خط"), ("a Buddha statue", "تمثال بوذا"),
                  ("a jade carving", "منحوتة من اليشم"), ("lacquer", "ورنيش اللك"), ("a dragon", "تنين"),
                  ("a hanging scroll", "لفافة معلّقة"), ("a celadon bowl", "وعاء سيلادون")],
    "Costume Institute": [("a dress", "فستان"), ("a pair of shoes", "حذاء"), ("a hat", "قبعة"), ("embroidery", "تطريز"),
                          ("lace", "دانتيل"), ("a fashion accessory", "إكسسوار أزياء"), ("a handbag", "حقيبة يد"),
                          ("a coat or jacket", "معطف أو سترة"), ("a corset", "مشد"), ("printed fabric", "قماش مطبوع")],
}
general_clues = [("gold", "ذهب"), ("bronze", "برونز"), ("wood", "خشب"), ("glass", "زجاج"), ("an animal figure", "شكل حيوان"),
                 ("a human figure", "شكل إنسان"), ("a geometric pattern", "زخرفة هندسية"), ("flowers", "زهور")]
clue_features = {d: text_features(["a photo of " + en for en, ar in clue_groups[d] + general_clues]) for d in clue_groups}

# How experts tell close departments apart (English, Arabic)
tips = {
    frozenset(["Egyptian Art", "Greek and Roman Art"]): (
        "Egyptian pieces often show hieroglyphs, stiff front-facing poses, limestone and blue faience. Greek and Roman pieces show natural poses, white marble, painted vases and Greek or Latin letters.",
        "القطع المصرية غالبًا فيها كتابة هيروغليفية ووقفة أمامية جامدة وحجر جيري وخزف أزرق. أما اليونانية والرومانية ففيها وقفات طبيعية ورخام أبيض وأوانٍ مرسومة وحروف يونانية أو لاتينية."),
    frozenset(["Arms and Armor", "Asian Art"]): (
        "Ask what it was made for: blades, guns and armor belong to Arms and Armor, even when they are Japanese. Decorative vases, paintings and statues belong to Asian Art.",
        "اسأل: لماذا صُنعت؟ السيوف والبنادق والدروع تتبع قسم الأسلحة والدروع حتى لو كانت يابانية. أما المزهريات واللوحات والتماثيل فتتبع الفن الآسيوي."),
    frozenset(["Costume Institute", "Asian Art"]): (
        "The Costume Institute collects fashion (dresses, shoes, accessories), mostly Western. Robes and textiles with Asian designs are often in Asian Art.",
        "معهد الأزياء يجمع الموضة (فساتين وأحذية وإكسسوارات) وأغلبها غربية. أما الأثواب والمنسوجات بزخارف آسيوية فغالبًا في الفن الآسيوي."),
    frozenset(["Arms and Armor", "Greek and Roman Art"]): (
        "Ancient helmets and weapons can sit in either. Very old bronze pieces in Greek or Roman style are usually Greek and Roman Art.",
        "الخوذ والأسلحة القديمة قد تكون في أي منهما. القطع البرونزية القديمة جدًا بطراز يوناني أو روماني غالبًا في قسم الفن اليوناني والروماني."),
    frozenset(["Arms and Armor", "Egyptian Art"]): (
        "Ancient Egyptian weapons are kept with Egyptian Art. Later European or Asian weapons are Arms and Armor.",
        "الأسلحة المصرية القديمة محفوظة في قسم الفن المصري. أما الأسلحة الأوروبية أو الآسيوية اللاحقة ففي قسم الأسلحة والدروع."),
}
default_tip = ("Look at the material, the style and what the object was used for.", "انظر إلى المادة والطراز ولماذا استُخدمت القطعة.")


def text_or_none(value):
    return None if pd.isna(value) or str(value).strip() == "" else str(value)


def gallery_name(value):
    value = text_or_none(value)
    return None if value is None else (value[:-2] if value.endswith(".0") else value)


def short_material(medium):
    medium = text_or_none(medium)
    return None if medium is None else medium.split(",")[0].split(";")[0].strip()


def met_link(object_id):
    return f"https://www.metmuseum.org/art/collection/search/{int(object_id)}"


def load_image_from_url(url):
    response = requests.get(url.strip(), timeout=15, headers={"User-Agent": "Mozilla/5.0 (Met Lens student project)"})
    response.raise_for_status()
    return Image.open(io.BytesIO(response.content))


def direction(lang):
    return "rtl" if lang == AR else "ltr"


# ---------------------------------------------------------------------------
# HTML pieces
# ---------------------------------------------------------------------------
def artwork_card(row, lang, extra=""):
    t = T[lang]
    title = html.escape(row["Title"])
    info = " · ".join(html.escape(x) for x in [text_or_none(row["Culture"]), text_or_none(row["Object Date"])] if x)
    gallery = gallery_name(row["Gallery Number"])
    badges = f'<span class="badge">{t["gallery"]} {html.escape(gallery)}</span>' if gallery else ""
    badges += extra
    return (f'<a class="art" href="{met_link(row["Object_ID"])}" target="_blank">'
            f'<img src="{row["thumb"]}" loading="lazy" alt="{title}">'
            f'<div class="overlay" dir="ltr"><div class="dept">{icons[row["Department"]]} {dept_name(row["Department"], lang)}</div>'
            f'<div class="title">{title}</div><div class="info">{info}</div>{badges}</div></a>')


def wall(rows, lang, extras=None):
    cards = [artwork_card(r, lang, extras[i] if extras else "") for i, (_, r) in enumerate(rows.iterrows())]
    return '<div class="wall">' + "".join(cards) + "</div>"


def note(text, lang):
    return f'<div class="note" dir="{direction(lang)}">{text}</div>'


def hero_html(lang):
    t = T[lang]
    covers = "".join(f'<img src="{u}">' for u in artworks[artworks["Gallery Number"].notna()].sample(12, random_state=7)["thumb"])
    return f"""
<div class="hero" dir="{direction(lang)}">
  <div class="mosaic">{covers}</div>
  <div class="hero-text">
    <div class="eyebrow">THE MET · MET LENS</div>
    <h1>Met Lens</h1>
    <p class="tagline">{t["tagline"]}</p>
    <p class="sub">{t["sub"]}</p>
    <div class="stats">
      <div><b>5,000</b><span>{t["s1"]}</span></div>
      <div><b>5</b><span>{t["s2"]}</span></div>
      <div><b>92.2%</b><span>{t["s3"]}</span></div>
      <div><b>SigLIP 2</b><span>{t["s4"]}</span></div>
    </div>
  </div>
</div>"""


# ---------------------------------------------------------------------------
# Tab 1: identify an artwork
# ---------------------------------------------------------------------------
def predict_department(image, url, lang):
    t = T[lang]
    if url and url.strip():
        try:
            image = load_image_from_url(url)
        except Exception:
            raise gr.Error(t["bad_link"])
    if image is None:
        raise gr.Error(t["need_photo"])

    features, probabilities, heatmap = siglip_look(image)   # the answer
    looks = {"SigLIP 2": (probabilities, heatmap),
             "ConvNeXtTiny": keras_look(convnext_model, image),
             "EfficientNetV2B0": keras_look(efficientnet_model, image)}
    order = np.argsort(probabilities)[::-1]
    best, second = class_names[order[0]], class_names[order[1]]
    top, gap = float(probabilities[order[0]]), float(probabilities[order[0]] - probabilities[order[1]])
    unit = features[0] / np.linalg.norm(features[0])

    # What SigLIP 2 noticed
    clue_list = clue_groups[best] + general_clues
    clue_order = np.argsort(clue_features[best] @ unit)[::-1][:4]
    top_clues = [clue_list[i][1 if lang == AR else 0] for i in clue_order]

    # Similar artworks and their likely story
    similarity = artwork_unit @ unit
    nearest = np.argsort(similarity)[::-1][:8]
    neighbours = artworks.iloc[nearest]

    def vote(values):
        scores = {}
        for value, weight in zip(values, similarity[nearest]):
            if value:
                scores[value] = scores.get(value, 0) + float(weight)
        return max(scores, key=scores.get) if scores else t["unknown"]

    culture = vote([text_or_none(v) for v in neighbours["Culture"]])
    period = vote([text_or_none(v) for v in neighbours["Period"]])
    material = vote([short_material(v) for v in neighbours["Medium"]])
    galleries = [gallery_name(g) for g in neighbours["Gallery Number"] if gallery_name(g)]

    # Verdict
    best_name, second_name = dept_name(best, lang), dept_name(second, lang)
    if top < 0.5:
        verdict = f'<div class="alert warn">🤔 {t["unsure"].format(d=best_name, p=f"{top:.0%}")}</div>'
    elif gap < 0.25:
        tip = tips.get(frozenset([best, second]), default_tip)[1 if lang == AR else 0]
        verdict = (f'<div class="alert warn">⚖️ {t["torn"].format(a=best_name, b=second_name)}'
                   f'<div class="tip"><b>{t["expert"]}</b> {html.escape(tip)}</div></div>')
    else:
        verdict = f'<div class="alert ok">✅ {t["sure"].format(d=best_name, p=f"{top:.0%}")}</div>'
    if similarity[nearest[0]] > 0.93:
        found = neighbours.iloc[0]
        verdict += (f'<div class="alert ok">🎯 {t["found"]} <a href="{met_link(found["Object_ID"])}" target="_blank">'
                    f'{html.escape(found["Title"])}</a></div>')

    # The guide's story (the browser can read it aloud)
    where = t["story_where"].format(g=galleries[0]) if galleries else t["story_storage"]
    # Only say what is really recorded for the similar artworks
    known = [t[key].format(x=value) for key, value in [("story_c", culture), ("story_p", period), ("story_m", material)] if value != t["unknown"]]
    joined = ("، " if lang == AR else ", ").join(known[:-1]) + (t["story_and"] if len(known) > 1 else "") + known[-1] if known else ""
    similar_text = f'{t["story_similar"]} {joined}.' if known else ""
    story = t["story_text"].format(d=best_name, s=similar_text, k1=top_clues[0], k2=top_clues[1], w=where)
    voice = "ar-SA" if lang == AR else "en-US"
    listen = (f'<button class="listen" data-text="{html.escape(story)}" '
              f'onclick="speechSynthesis.cancel();var u=new SpeechSynthesisUtterance(this.dataset.text);'
              f'u.lang=\'{voice}\';u.rate=0.95;speechSynthesis.speak(u);">{t["listen"]}</button>')

    chips = "".join(f'<span class="chip">{html.escape(c)}</span>' for c in top_clues)
    where_value = f'{t["gallery"]} {html.escape(galleries[0])}' if galleries else t["storage"]
    guide = f"""
<div class="guide" dir="{direction(lang)}">
  <div class="eyebrow">{icons[best]} MET LENS</div>
  <h2>{best_name}</h2>
  {verdict}
  <div class="story"><div class="story-head"><span>{t["story"]}</span>{listen}</div><p>{html.escape(story)}</p></div>
  <div class="label">{t["noticed"]}</div><div>{chips}</div>
  <div class="label">{t["facts"]}</div>
  <div class="facts">
    <div><span>{t["culture"]}</span><b dir="auto">{html.escape(culture)}</b></div>
    <div><span>{t["period"]}</span><b dir="auto">{html.escape(period)}</b></div>
    <div><span>{t["material"]}</span><b dir="auto">{html.escape(material)}</b></div>
    <div><span>{t["where"]}</span><b>{where_value}</b></div>
  </div>
</div>"""

    extras = [f'<span class="badge">{t["similar_pct"].format(p=f"{s:.0%}")}</span>' for s in similarity[nearest]]
    similar_html = f'<div class="label" dir="{direction(lang)}">{t["similar"]}</div>' + wall(neighbours, lang, extras)

    state = {"prediction": best, "confidence": top, "url": url or ""}
    cam = grad_cam_html(image, looks, lang)
    return image, cam, guide, similar_html, state, gr.update(visible=True), ""


def save_feedback(state, is_correct, correct_department, lang):
    if not state:
        raise gr.Error(T[lang]["first"])
    row = pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"),
                         "prediction": state["prediction"], "confidence": round(state["confidence"], 3),
                         "is_correct": is_correct,
                         "correct_department": state["prediction"] if is_correct else correct_department,
                         "url": state["url"]}])
    row.to_csv(feedback_file, mode="a", header=not os.path.exists(feedback_file), index=False)
    return T[lang]["thanks"]


# ---------------------------------------------------------------------------
# Tab 2: search the museum with words (English or Arabic)
# ---------------------------------------------------------------------------
def search_museum(query, department, lang):
    if not query or not query.strip():
        return note(T[lang]["search_hint"], lang)
    scores = artwork_unit @ text_features(["a photo of " + query.strip()])[0]
    if department != "All":
        scores = np.where(artworks["Department"] == department, scores, -1)
    return wall(artworks.iloc[np.argsort(scores)[::-1][:16]], lang)


# ---------------------------------------------------------------------------
# Tab 3: explore the museum
# ---------------------------------------------------------------------------
top_cultures = artworks["Culture"].value_counts().head(30).index.tolist()
# A cover photo for each room, chosen by SigLIP 2 from a short description
cover_words = {"Arms and Armor": "a full suit of shining armor", "Asian Art": "a blue and white Chinese porcelain vase",
               "Costume Institute": "an elegant evening dress on a mannequin", "Egyptian Art": "an ancient Egyptian statue",
               "Greek and Roman Art": "a painted Greek vase"}
room_covers = {}
for d, words in cover_words.items():
    scores = np.where(artworks["Department"] == d, artwork_unit @ text_features(["a photo of " + words])[0], -1)
    room_covers[d] = artworks.iloc[int(np.argmax(scores))]["thumb"]


def artwork_of_the_day(lang):
    t = T[lang]
    pool = artworks[artworks["Is Highlight"]]   # only the museum highlights
    row = pool.sample(1, random_state=date.today().toordinal()).iloc[0]
    gallery = gallery_name(row["Gallery Number"])
    facts = [x for x in [text_or_none(row["Culture"]), text_or_none(row["Object Date"]), short_material(row["Medium"])] if x]
    where = f'<span class="badge dark">{t["gallery"]} {html.escape(gallery)}</span>' if gallery else ""
    return f"""
<div class="spotlight" dir="{direction(lang)}">
  <img src="{row["thumb"]}">
  <div class="spot-text">
    <div class="eyebrow">★ {t["today"]} · {date.today().strftime("%d/%m/%Y")}</div>
    <h2 dir="ltr">{html.escape(row["Title"])}</h2>
    <div class="spot-dept">{icons[row["Department"]]} {dept_name(row["Department"], lang)}</div>
    <p dir="ltr">{" · ".join(html.escape(f) for f in facts)}</p>
    {where}
    <a class="met-btn" href="{met_link(row["Object_ID"])}" target="_blank">{t["open_met"]}</a>
  </div>
</div>"""


def explore(room, culture, on_view, seed, lang):
    t = T[lang]
    rows = artworks
    if room != "All":
        rows = rows[rows["Department"] == room]
    if culture != "All":
        rows = rows[rows["Culture"] == culture]
    if on_view:
        rows = rows[rows["Gallery Number"].notna()]
    if len(rows) == 0:
        return note(t["none"], lang)
    rows = rows.sample(frac=1, random_state=seed)
    return f'<div class="label" dir="{direction(lang)}">{t["showing"].format(n=len(rows))}</div>' + wall(rows.head(40), lang)


# ---------------------------------------------------------------------------
# Tab 4: about the project
# ---------------------------------------------------------------------------
# The best 3 models of the project (test set, 800 images). All attempts are kept in the notebook.
results = [
    ["Attempt 4 - SigLIP 2 + Keras head ⭐", 0.922, 0.919, 0.917, 0.918],
    ["Attempt 2 - ConvNeXtTiny (fine-tuned)", 0.884, 0.879, 0.878, 0.878],
    ["Attempt 3 - EfficientNetV2B0 (RMSprop)", 0.868, 0.862, 0.861, 0.861],
]

# F1-score of each department for the best 3 models (from the classification reports)
department_f1 = {
    "Arms and Armor":      [0.94, 0.90, 0.87],
    "Asian Art":           [0.91, 0.87, 0.83],
    "Costume Institute":   [0.99, 0.96, 0.95],
    "Egyptian Art":        [0.85, 0.80, 0.80],
    "Greek and Roman Art": [0.89, 0.87, 0.86],
}


explain_dir = os.path.join(app_dir, "explain")


def image_data(path):
    import base64
    return "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()


def explain_html(lang):
    # One artwork seen by the best 3 models, with Grad-CAM (made once by make_gradcam.py)
    summary_path = os.path.join(explain_dir, "summary.json")
    if not os.path.exists(summary_path):
        return ""
    import json
    summary = json.load(open(summary_path, encoding="utf-8"))
    if lang == AR:
        title, sub = "صورة واحدة، 3 نماذج", "كل نموذج يرى نفس القطعة. اللون الأحمر في خريطة Grad-CAM هو الجزء الذي اعتمد عليه النموذج أكثر."
        true_label = "القسم الصحيح"
        original = "الصورة الأصلية"
    else:
        title, sub = "One artwork, three models", "Each model sees the same piece. Red in the Grad-CAM map shows what the model relied on most."
        true_label = "True department"
        original = "Original photo"
    cards = f'<div class="xcard"><img src="{image_data(os.path.join(explain_dir, "original.png"))}"><h4>{original}</h4>' \
            f'<p>{true_label}: <b>{dept_name(summary["true"], lang)}</b></p></div>'
    for name, top3 in summary["models"].items():
        correct = top3[0][0] == summary["true"]
        bars = "".join(f'<div class="xrow"><span>{dept_name(d, lang)}</span><div class="bar"><i style="width:{p * 100:.0f}%"></i></div><b>{p:.0%}</b></div>' for d, p in top3)
        cards += (f'<div class="xcard"><img src="{image_data(os.path.join(explain_dir, name.replace(" ", "_") + ".png"))}">'
                  f'<h4>{name} {"✅" if correct else "❌"}</h4>{bars}'
                  f'<p class="xnote">{summary.get("notes", {}).get(name, ["", ""])[1 if lang == AR else 0]}</p></div>')
    return f'<h2>{title}</h2><p>{sub}</p><div class="xgrid">{cards}</div>'


def look_alikes_html(lang):
    """A real pair from our dataset: they look alike, but The Met keeps them in different departments."""
    text = ("تميمتان من الفيانس للإله المصري «بس». واحدة في الفن المصري، والثانية في الفن اليوناني والروماني." if lang == AR else
            "Two faience amulets of the Egyptian god Bes. One is in Egyptian Art, the other is in Greek and Roman Art.")
    photos = ""
    for object_id in [551490, 243742]:
        row = artworks[artworks["Object_ID"] == object_id].iloc[0]
        photos += (f'<a href="https://www.metmuseum.org/art/collection/search/{object_id}" target="_blank">'
                   f'<img loading="lazy" alt="{html.escape(row["Title"])}" src="{row["thumb"]}">'
                   f'<span>{icons[row["Department"]]} {dept_name(row["Department"], lang)}</span></a>')
    return f'<div class="info-card pair"><div class="two">{photos}</div><p>{text}</p></div>'


def limits_html(lang):
    if lang == AR:
        return """<h2>قيود المشروع</h2><div class="info-card limits"><ul>
<li><b>الفن المصري والفن اليوناني والروماني هما الأضعف.</b> في أفضل نموذج لدينا (SigLIP 2) حصلا على أقل F1: <b>0.85</b> للمصري و<b>0.89</b> لليوناني والروماني.
ويخلط النموذج بينهما أحيانًا، لأن فيهما قطعًا متشابهة مثل المصابيح الفخارية والخرز الزجاجي والتمائم.</li>
<li><b>خمسة أقسام فقط.</b> أي صورة من قسم آخر سيضعها النموذج في أحد هذه الأقسام الخمسة.</li>
<li><b>صور متحف نظيفة.</b> تدرّب النموذج على صور بخلفية بسيطة، وقد تقل دقته مع صور الهاتف.</li></ul></div>"""
    return """<h2>Limitations</h2><div class="info-card limits"><ul>
<li><b>Egyptian Art and Greek and Roman Art are the weakest.</b> In our best model (SigLIP 2) they have the lowest F1: <b>0.85</b> for Egyptian and <b>0.89</b> for Greek and Roman.
The model sometimes mixes them up, because both have similar objects such as clay lamps, glass beads and amulets.</li>
<li><b>Only 5 departments.</b> A photo from any other department will still get one of these 5 names.</li>
<li><b>Clean museum photos.</b> The model learned from photos with simple backgrounds, so it may be less accurate with phone photos.</li></ul></div>"""


def about_html(lang):
    if lang == AR:
        intro = f"""<div class="eyebrow">المشكلة</div><h2 class="first">قطع متشابهة، وأقسام مختلفة</h2>
<p>ينشر متحف المتروبوليتان بيانات <b>أكثر من 470,000 قطعة فنية</b>، وكل قطعة تتبع قسمًا واحدًا. المشكلة ليست الوقت فقط، فالشكل وحده قد يخدع.
قد تتشابه قطعتان في المادة واللون والشكل وحتى في الرموز المرسومة عليهما، ومع ذلك تكون كل واحدة في قسم مختلف، لأن القسم يعتمد أيضًا على الحضارة والفترة ومكان الصنع والاستخدام.</p>
<p>وهذا يجعل تصنيف صورة بدون معلومات صعبًا، ويحتاج إلى خبير يراجع التفاصيل. وإذا وُضعت القطعة في القسم الخطأ، يصعب على الباحث أن يجدها.</p>
<h2>مثال حقيقي من بيانات المتحف</h2>
{look_alikes_html(AR)}
<div class="cards2">
<div class="info-card"><div class="eyebrow">الفائدة</div><h3>كيف يفيد هذا المشروع؟</h3><ul>
<li><b>اقتراح سريع:</b> يقترح القسم من الصورة فقط، مع نسبة الثقة لكل قسم.</li>
<li><b>تركيز الجهد:</b> إذا كانت الثقة منخفضة، يعرف الموظف أن القطعة تحتاج مراجعة خبير.</li>
<li><b>سبب واضح:</b> خريطة Grad-CAM تبيّن الأجزاء التي أثّرت في القرار.</li>
<li><b>مقارنة أسهل:</b> يعرض قطعًا مشابهة من المتحف مع معلوماتها.</li></ul></div>
<div class="info-card"><div class="eyebrow">المستخدمون</div><h3>الفئة المستهدفة</h3><ul>
<li><b>موظفو المتحف:</b> لفرز الصور الجديدة ومراجعة القطع المتشابهة.</li>
<li><b>الباحثون:</b> للعثور على قطع متشابهة بين الأقسام والحضارات.</li></ul>
<p>النموذج يقترح، والإنسان يتخذ القرار النهائي.</p></div>
</div>
<h2>ماذا جرّبنا</h2>
<ol><li><b>المحاولة 1:</b> نموذجا ResNet50V2 وEfficientNetV2B0 المدرّبان مسبقًا مع طبقة تصنيف جديدة.</li>
<li><b>المحاولة 2:</b> ثلاثة نماذج مع fine-tuning لآخر كتلتين، ووزن إضافي للفن المصري.</li>
<li><b>المحاولة 3:</b> تغيير الـ optimizer إلى SGD وRMSprop بدل Adam.</li>
<li><b>المحاولة 4:</b> نموذج من خارج Keras، <b>SigLIP 2</b> من Google، مع طبقة Keras صغيرة.</li></ol>
<h2>لماذا فاز SigLIP 2؟</h2>
<p>تعلّم SigLIP 2 من عدد ضخم من الصور <b>مع أوصافها النصية</b>، فهو يعرف مسبقًا معاني مثل "مصري" و"تمثال رخامي" و"سيف ساموراي".
لهذا يستطيع هذا التطبيق البحث بالكلمات، حتى بالعربي، وشرح ما لاحظه. والفن المصري، أصعب قسم، ارتفع فيه F1 من <b>0.74</b> إلى <b>0.85</b>.</p>"""
        head_row = ["النموذج", "الدقة", "Precision", "Recall", "F1"]
    else:
        intro = f"""<div class="eyebrow">The problem</div><h2 class="first">Similar objects, different departments</h2>
<p>The Metropolitan Museum of Art shares data for <b>more than 470,000 artworks</b>, and each one belongs to one department. The problem is not only time: looks can be misleading.
Two objects can share the same material, color, shape and even the same symbols, but still belong to different departments, because the department also depends on the culture, the period, the place and the use.</p>
<p>This makes it hard to sort a photo that comes without information, and an expert has to check the details. If an object is placed in the wrong department, it is harder for researchers to find it.</p>
<h2>A real example from the museum data</h2>
{look_alikes_html(EN)}
<div class="cards2">
<div class="info-card"><div class="eyebrow">The benefit</div><h3>How does this project help?</h3><ul>
<li><b>Fast suggestion:</b> it suggests a department from the photo only, with a confidence for each department.</li>
<li><b>Better use of time:</b> when the confidence is low, staff know that the object needs an expert.</li>
<li><b>Clear reason:</b> the Grad-CAM map shows which parts of the photo affected the answer.</li>
<li><b>Easier comparison:</b> it shows similar museum objects with their information.</li></ul></div>
<div class="info-card"><div class="eyebrow">The users</div><h3>Target Audience</h3><ul>
<li><b>Museum staff:</b> to sort new photos and review objects that look alike.</li>
<li><b>Researchers:</b> to find similar objects across departments and cultures.</li></ul>
<p>The model suggests, and a person makes the final decision.</p></div>
</div>
<h2>What we tried</h2>
<ol><li><b>Attempt 1:</b> pretrained ResNet50V2 and EfficientNetV2B0 with a new classifier.</li>
<li><b>Attempt 2:</b> three models with fine-tuning of the last 2 blocks, and a class weight for Egyptian Art.</li>
<li><b>Attempt 3:</b> changing the optimizer (SGD and RMSprop instead of Adam).</li>
<li><b>Attempt 4:</b> a model from outside Keras, <b>SigLIP 2</b> by Google, with a small Keras head.</li></ol>
<h2>Why SigLIP 2 won</h2>
<p>SigLIP 2 learned from a huge number of images <b>together with their text descriptions</b>, so it already knows ideas like "Egyptian", "marble statue" or "samurai sword".
That is why this app can search with words, even in Arabic, and explain what it noticed. Egyptian Art, the hardest department, went from F1 <b>0.74</b> to <b>0.85</b>.</p>"""
        head_row = ["Model", "Accuracy", "Precision", "Recall", "F1"]

    best = max(r[1] for r in results)
    rows = ""
    for name, *scores in results:
        winner = ' class="winner"' if scores[0] == best else ""
        bar = f'<div class="bar"><i style="width:{(scores[0] - 0.75) / 0.2 * 100:.0f}%"></i></div>'
        rows += f'<tr{winner}><td dir="ltr">{name}</td><td>{scores[0]:.3f}{bar}</td>' + "".join(f"<td>{s:.3f}</td>" for s in scores[1:]) + "</tr>"
    table = "<div class='table-scroll'><table class='results'><tr>" + "".join(f"<th>{h}</th>" for h in head_row) + f"</tr>{rows}</table></div>"

    # F1 of each department for the 3 models (best value in each row is highlighted)
    dept_title = "F1 لكل قسم في أفضل 3 نماذج" if lang == AR else "F1-score of each department (best 3 models)"
    dept_head = [("القسم" if lang == AR else "Department"), "SigLIP 2", "ConvNeXt<wbr>Tiny", "Efficient<wbr>NetV2B0"]
    dept_rows = ""
    for d, scores in department_f1.items():
        cells = "".join(f'<td class="{"top" if v == max(scores) else ""}">{v:.2f}<div class="bar"><i style="width:{(v - 0.7) / 0.3 * 100:.0f}%"></i></div></td>' for v in scores)
        dept_rows += f"<tr><td>{icons[d]} {dept_name(d, lang)}</td>{cells}</tr>"
    dept_table = f"<h2>{dept_title}</h2><div class='table-scroll'><table class='results dept'><tr>" + "".join(f"<th>{h}</th>" for h in dept_head) + f"</tr>{dept_rows}</table></div>"
    return f'<div class="about" dir="{direction(lang)}">{intro}{table}{dept_table}{limits_html(lang)}{explain_html(lang)}</div>'


# ---------------------------------------------------------------------------
# Tab 5: game - Odd One Out
# ---------------------------------------------------------------------------
# What SigLIP 2 predicts for every artwork (the AI player uses this)
ai_choice = keras.ops.convert_to_numpy(siglip_head(artwork_features, training=False)).argmax(axis=1)
test_rows = artworks[artworks["split"] == "test"]


def make_round():
    # 3 artworks from one department + 1 intruder from another department that LOOKS similar
    department = random.choice(class_names)
    three = test_rows[test_rows["Department"] == department].sample(3).index.tolist()
    centre = artwork_unit[three].mean(axis=0)
    others = test_rows[test_rows["Department"] != department].index.to_numpy()
    closest = others[np.argsort(artwork_unit[others] @ centre)[::-1][:8]]
    intruder = int(random.choice(closest))
    items = three + [intruder]
    random.shuffle(items)
    return items, items.index(intruder)


def ai_pick(items):
    # The AI predicts the department of the 4 pieces and picks the one that does not match the others
    predicted = [ai_choice[i] for i in items]
    majority = max(set(predicted), key=predicted.count)
    different = [k for k, p in enumerate(predicted) if p != majority]
    if len(different) == 1:
        return different[0]
    unit = artwork_unit[items]
    return int(np.argmin((unit @ unit.T).sum(axis=1)))     # otherwise: the least similar piece


def new_game():
    items, intruder = make_round()
    return {"round": 1, "items": items, "intruder": intruder, "answered": False, "you": 0, "ai": 0, "streak": 0, "message": ""}


def gallery_items(g):
    return [(artworks.loc[i, "thumb"], None) for i in g["items"]]


def game_panel(g, lang):
    t = T[lang]
    stats = (f'<div class="gstats"><div><b>{g["you"]}</b><span>{t["you"]}</span></div>'
             f'<div><b>{g["ai"]}</b><span>{t["ai_name"]}</span></div>'
             f'<div><b>🔥 {g["streak"]}</b><span>{t["streak"]}</span></div></div>')
    head = (f'<div class="game" dir="{direction(lang)}"><div class="ghead"><div><h2 class="gtitle">{t["game_title"]}</h2>'
            f'<p>{t["game_rules"]}</p></div>{stats}</div>')
    if g["round"] > 10:
        result = t["g_win"] if g["you"] > g["ai"] else t["g_lose"] if g["you"] < g["ai"] else t["g_tie"]
        return head + f'<div class="gend"><h2>{t["g_end"]} {result}</h2><p>{t["g_vs"].format(u=g["you"], a=g["ai"])}</p></div></div>'
    status = g["message"] if g["answered"] else f'👆 {t["find"]}'
    return head + f'<div class="eyebrow">{t["round_n"].format(k=g["round"])}</div><div class="gmsg">{status}</div></div>'


def reveal_cards(g, lang, chosen):
    # After answering: show the department of every piece
    t = T[lang]
    cards = ""
    for k, i in enumerate(g["items"]):
        row = artworks.loc[i]
        cls = "rcard intruder" if k == g["intruder"] else "rcard"
        if k == chosen and k != g["intruder"]:
            cls += " wrong"
        badge = f'<span class="rbadge">{t["intruder"]}</span>' if k == g["intruder"] else ""
        cards += (f'<a class="{cls}" href="{met_link(row["Object_ID"])}" target="_blank"><img src="{row["thumb"]}">{badge}'
                  f'<div><b>{icons[row["Department"]]} {dept_name(row["Department"], lang)}</b><span dir="ltr">{html.escape(row["Title"])}</span></div></a>')
    return f'<div class="reveal" dir="{direction(lang)}">{cards}</div>'


def choose(g, evt: gr.SelectData, lang):
    t = T[lang]
    if g is None or g["answered"] or g["round"] > 10:
        return g, game_panel(g, lang), gr.update(), gr.update(), gr.update()
    chosen = evt.index
    intruder_dept = artworks.loc[g["items"][g["intruder"]], "Department"]
    other_dept = artworks.loc[g["items"][(g["intruder"] + 1) % 4], "Department"]
    right = chosen == g["intruder"]
    ai_right = ai_pick(g["items"]) == g["intruder"]
    g["you"] += int(right)
    g["ai"] += int(ai_right)
    g["streak"] = g["streak"] + 1 if right else 0
    g["answered"] = True
    message = (t["g_right"] if right else t["g_wrong"]).format(d=dept_name(intruder_dept, lang), o=dept_name(other_dept, lang))
    g["message"] = message + "<br>" + t["g_ai"].format(m=t["g_ai_ok"] if ai_right else t["g_ai_bad"])
    return g, game_panel(g, lang), gr.update(visible=False), reveal_cards(g, lang, chosen), gr.update(visible=True)


def next_round(g, lang):
    g["round"] += 1
    if g["round"] <= 10:
        g["items"], g["intruder"] = make_round()
        g["answered"], g["message"] = False, ""
        return g, game_panel(g, lang), gr.update(value=gallery_items(g), visible=True), "", gr.update(visible=False)
    return g, game_panel(g, lang), gr.update(visible=False), "", gr.update(visible=False)


def start_game(lang):
    g = new_game()
    return g, game_panel(g, lang), gr.update(value=gallery_items(g), visible=True), "", gr.update(visible=False)


# ---------------------------------------------------------------------------
# Design
# ---------------------------------------------------------------------------
head = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&family=Playfair+Display:wght@600;700&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
"""

css = """
/* ---------- Colours (the same in light and dark mode) ---------- */
:root, .dark, .gradio-container, .gradio-container.dark {
  --ivory: #f7f2e9; --paper: #fffdf8; --ink: #1f1a17; --muted: #655b53; --red: #a6192e; --gold: #84622b; --line: #e6dccb;
  --body-background-fill: #f7f2e9; --background-fill-primary: #fffdf8; --background-fill-secondary: #f7f2e9;
  --body-text-color: #1f1a17; --body-text-color-subdued: #655b53; --block-background-fill: #fffdf8; --block-border-color: #e6dccb;
  --block-label-background-fill: #fffdf8; --block-label-text-color: #655b53; --block-title-text-color: #1f1a17; --block-info-text-color: #655b53;
  --border-color-primary: #e6dccb; --input-background-fill: #ffffff; --input-border-color: #d8ccb8; --input-placeholder-color: #7b7068;
  --checkbox-label-text-color: #1f1a17; --checkbox-label-background-fill: #ffffff; --checkbox-background-color: #ffffff;
  --button-secondary-background-fill: #ffffff; --button-secondary-text-color: #1f1a17; --link-text-color: #a6192e;
  --block-title-background-fill: transparent; --block-title-text-weight: 600; --block-title-padding: 0; --block-title-border-width: 0px;
  color-scheme: light;
}

/* ---------- Page ---------- */
body, gradio-app, .gradio-container, .main, .main > .wrap { background: var(--ivory) !important; }
.gradio-container { width: 100% !important; min-width: 0 !important; box-sizing: border-box !important; max-width: 1200px !important; margin: auto !important;
  padding: clamp(8px, 2vw, 20px) clamp(12px, 3vw, 28px) 40px !important; font-family: 'Inter', 'Cairo', sans-serif !important; color: var(--ink) !important; }
.gradio-container .main { padding: 0 !important; }
.gradio-container .prose, .gradio-container .prose :is(p, li, b, td, th, h2, h3, h4) { color: inherit; }
[dir=rtl], [dir=rtl] * { font-family: 'Cairo', sans-serif !important; letter-spacing: 0 !important; }
[dir=rtl] [dir=ltr], [dir=rtl] [dir=ltr] * { font-family: 'Inter', 'Cairo', sans-serif !important; }
footer { display: none !important; }
.gradio-container img { max-width: 100%; }
.gradio-container :is(button, a, input):focus-visible { outline: 3px solid var(--red) !important; outline-offset: 2px; }

/* One frame only: our own cards already have a border */
.block, .form, .panel { background: var(--paper) !important; border-color: var(--line) !important; border-radius: 16px !important; box-shadow: none !important; }
.block:has(> .html-container), .block:has(> .html-container) > .html-container { background: transparent !important; border: none !important; padding: 0 !important; overflow: visible !important; }
.form:has(> #lang), .block:has(> .prose), .block:has([data-testid=markdown]) { background: transparent !important; border: none !important; padding: 0 !important; }
.tabitem { padding: 8px 0 0 !important; border: none !important; }

/* Headings */
.hero h1, .guide h2, .spotlight h2, .gtitle, .gend h2, .about h2, .info-card h3, .stats b, .gstats b { font-family: 'Playfair Display', 'Cairo', serif !important; color: var(--ink); line-height: 1.25; }
.eyebrow, .label { font-size: 12px; letter-spacing: 1.2px; text-transform: uppercase; font-weight: 600; }
.eyebrow { color: var(--gold); }
.label { color: var(--muted); margin: 20px 0 8px; }

/* ---------- Language switch ---------- */
#lang, #lang > div { background: transparent !important; border: none !important; }
#lang { width: fit-content !important; min-width: 0 !important; margin-inline-start: auto; padding: 0 !important; }

/* ---------- Header ---------- */
.hero { position: relative; border-radius: 22px; overflow: hidden; background: #15110f; }
.mosaic { position: absolute; inset: 0; display: grid; grid-template-columns: repeat(6, 1fr); grid-template-rows: repeat(2, 1fr); opacity: .45; }
.mosaic img { width: 100%; height: 100%; object-fit: cover; margin: 0; border-radius: 0; }
.hero::after { content: ""; position: absolute; inset: 0; background: linear-gradient(100deg, rgba(21,17,15,.96) 0%, rgba(21,17,15,.84) 50%, rgba(120,18,34,.6) 100%); }
.hero[dir=rtl]::after { transform: scaleX(-1); }
.hero-text { position: relative; z-index: 2; padding: clamp(22px, 4vw, 40px); }
.hero .eyebrow { color: #e2c48f; }
.hero h1 { font-size: clamp(36px, 6vw, 56px); margin: 4px 0 6px; color: #fff !important; }
.hero .tagline { font-size: clamp(17px, 2.2vw, 21px); margin: 0 0 6px; color: #fff !important; max-width: 640px; line-height: 1.45; }
.hero .sub { font-size: 15px; margin: 0; color: #ddd5cc !important; max-width: 640px; line-height: 1.6; }
.stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-top: 22px; max-width: 640px; }
.stats div { border: 1px solid rgba(226,196,143,.4); background: rgba(21,17,15,.45); padding: 10px 14px; border-radius: 12px; }
.stats b { display: block; font-size: clamp(18px, 2.4vw, 22px); color: #fff !important; white-space: nowrap; }
.stats span { font-size: 12.5px; color: #ddd5cc; }

/* ---------- Tabs ---------- */
[role=tablist] { justify-content: center; }
.tab-container button { font-size: 16px !important; padding: 12px 20px !important; color: var(--muted) !important; }
.tab-container button[aria-selected=true], .tab-container button.selected { color: var(--red) !important; font-weight: 600; }

/* ---------- Buttons and inputs ---------- */
.gradio-container input:not([type=range]):not([type=radio]):not([type=checkbox]), .gradio-container textarea { background: #fff !important; color: var(--ink) !important; font-size: 16px !important; }
.image-container, .image-frame, [data-testid=image] > div { background: #fff !important; }
button.primary, button.secondary { min-height: 46px; border-radius: 12px !important; font-size: 16px !important; font-weight: 600 !important; }
button.primary { background: var(--red) !important; color: #fff !important; border: none !important; box-shadow: none !important; }
button.primary:hover { background: #8a1225 !important; }
button.secondary { background: #fff !important; color: var(--ink) !important; border: 1px solid #d8ccb8 !important; }
button.secondary:hover { border-color: var(--red) !important; }

.gradio-container input[type=checkbox] { border: 2px solid #8b7f74 !important; width: 20px; height: 20px; }
.gradio-container input[type=checkbox]:checked { background-color: var(--red) !important; border-color: var(--red) !important; }

/* ---------- Tab 1: the answer ---------- */
.guide, .cam, .game, .about, .spotlight, .note { background: var(--paper); border: 1px solid var(--line); border-radius: 18px; padding: clamp(16px, 2.6vw, 26px); color: var(--ink); }
.guide h2 { font-size: clamp(26px, 4vw, 34px); margin: 4px 0 10px; }
.alert { padding: 12px 16px; border-radius: 12px; margin: 8px 0; font-size: 15px; line-height: 1.6; }
.alert.ok { background: #eef6ef; border: 1px solid #b9d9be; }
.alert.warn { background: #fbf3e4; border: 1px solid #ead2a2; }
.alert a { color: var(--red); }
.tip { margin-top: 8px; font-size: 14px; }
.story { margin: 14px 0 0; padding: 16px; border-radius: 14px; background: #faf3e6; }
.story-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; color: var(--gold); font-weight: 600; font-size: 14px; }
.story p { margin: 8px 0 0; font-size: 16px; line-height: 1.75; }
.listen { background: var(--ink); color: #fff; border: none; border-radius: 999px; padding: 8px 16px; min-height: 38px; cursor: pointer; font-size: 14px; white-space: nowrap; }
.listen:hover { background: var(--red); }
.chip { display: inline-block; padding: 6px 14px; margin: 0 0 6px; margin-inline-end: 6px; border-radius: 999px; background: #fff; border: 1px solid #cdb48a; font-size: 14px; }
.facts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
.facts div { padding: 12px 14px; border-radius: 12px; background: #fff; border: 1px solid var(--line); }
.facts span { display: block; font-size: 13px; color: var(--muted); }
.facts b { font-size: 15px; overflow-wrap: anywhere; }
.note { text-align: center; color: var(--muted); font-size: 16px; padding-block: 36px; }

/* Live Grad-CAM */
.cam { --map: 1; }
.cam-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 12px; }
.cam-head h3 { margin: 0; font-size: clamp(21px, 3vw, 27px); font-family: 'Playfair Display', 'Cairo', serif; color: var(--ink); }
.mgrid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }
.mcard { background: #fff; border: 1px solid var(--line); border-radius: 16px; padding: 14px; }
.mcard.chosen { border: 2px solid var(--red); }
.mhead { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 2px 8px; }
.mhead b { font-size: 18px; } .mhead span { font-size: 13px; color: var(--muted); }
.mrole { font-size: 13.5px; color: var(--muted); margin: 2px 0 12px; }
.chosen .mrole { color: var(--red); font-weight: 600; }
.mcard .cam-photo { background: #15110f; }
.mbars { margin-top: 14px; }
.cam-play.wait * { animation-play-state: paused !important; }
.cam-photo { position: relative; width: fit-content; max-width: 100%; margin: 0 auto; border-radius: 14px; overflow: hidden; background: #15110f; }
.cam-photo img { margin: 0 !important; border-radius: 0 !important; }
.cam-base { display: block; max-width: 100%; max-height: 320px; }
.cam-map { position: absolute; inset: 0; opacity: var(--map); }
.cam-layer { position: absolute; inset: 0; width: 100% !important; height: 100% !important; max-width: none !important; opacity: 0; animation: cam-in .8s ease-out forwards; }
@keyframes cam-in { from { opacity: 0; transform: scale(1.03); } to { opacity: 1; transform: none; } }
.cam-ring { position: absolute; width: 46px; height: 46px; margin: -23px 0 0 -23px; border: 3px solid #fff; border-radius: 50%; box-shadow: 0 0 12px rgba(0,0,0,.6); opacity: 0; animation: cam-ring 1.4s ease-in-out 2s 4 forwards; }
@keyframes cam-ring { 0% { opacity: 0; transform: scale(1.7); } 40%, 100% { opacity: 1; transform: scale(1); } }
.cam-scan { position: absolute; left: 0; right: 0; top: -30%; height: 30%; pointer-events: none; border-bottom: 3px solid #ffe2a8; background: linear-gradient(transparent, rgba(255,214,140,.55)); animation: cam-scan 1s ease-in-out 2 forwards; }
@keyframes cam-scan { from { top: -30%; } to { top: 101%; } }
.cam-answer { width: fit-content; margin: 12px auto 0; background: var(--ink); color: #fff; font-weight: 600; font-size: 15px; padding: 8px 16px; border-radius: 999px; opacity: 0; animation: cam-in .5s ease-out 4.6s forwards; }
.cam-slider { display: flex; align-items: center; gap: 12px; margin: 14px 0 0; font-size: 14px; color: var(--muted); }
.cam-slider input { flex: 1; min-width: 0; height: 28px; accent-color: var(--red); }
.xnote { font-size: 13.5px !important; color: var(--muted) !important; margin: 10px 0 0 !important; line-height: 1.6; }

/* ---------- Pictures wall ---------- */
.wall { column-count: 4; column-gap: 14px; }
.art { display: block; position: relative; margin-bottom: 14px; break-inside: avoid; border-radius: 14px; overflow: hidden; background: #fff; border: 1px solid var(--line); text-decoration: none !important; }
.art img { width: 100%; display: block; margin: 0; border-radius: 0; transition: transform .5s ease; }
.overlay { padding: 12px 14px; }
.overlay .dept { font-size: 12px; font-weight: 600; color: var(--gold); }
.overlay .title { font-size: 15px; font-weight: 600; margin: 3px 0; color: var(--ink); line-height: 1.4; overflow-wrap: anywhere; }
.overlay .info { font-size: 13px; color: var(--muted); }
.badge { display: inline-block; margin-top: 6px; margin-inline-end: 4px; padding: 2px 10px; border-radius: 999px; font-size: 12px; background: #f3e9d8; color: var(--ink); }
.badge.dark { background: var(--ink); color: #fff; font-size: 13px; padding: 5px 12px; }
/* With a mouse, the words appear over the picture */
@media (hover: hover) and (min-width: 901px) {
  .overlay { position: absolute; inset: auto 0 0 0; padding: 40px 14px 14px; opacity: 0; transition: opacity .25s; background: linear-gradient(transparent, rgba(21,17,15,.92) 45%); }
  .art:hover img { transform: scale(1.04); }
  .art:hover .overlay, .art:focus-visible .overlay { opacity: 1; }
  .overlay .dept { color: #eccf98; } .overlay .title { color: #fff; } .overlay .info { color: #ddd5cc; }
}

/* ---------- Explore ---------- */
.spotlight { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.2fr); gap: 26px; align-items: center; }
.spotlight img { width: 100%; max-height: 340px; object-fit: contain; border-radius: 14px; background: #f1ebe0; margin: 0; }
.spotlight h2 { font-size: clamp(22px, 3vw, 28px); margin: 6px 0; }
[dir=rtl] .spotlight [dir=ltr] { text-align: right; }
.spot-dept { color: var(--red); font-weight: 600; }
.spotlight p { color: var(--muted) !important; margin: 6px 0 12px; }
.met-btn { display: inline-block; margin-top: 10px; padding: 11px 18px; border-radius: 12px; background: var(--red); color: #fff !important; text-decoration: none !important; font-weight: 600; }
#rooms { display: grid !important; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px; }
button.room { min-width: 0 !important; width: 100%; min-height: 140px !important; border-radius: 14px !important; font-size: 15px !important; font-weight: 600 !important; line-height: 1.35;
  background-color: #2a2420 !important; background-size: cover !important; background-position: center !important; border: 3px solid transparent !important;
  box-shadow: inset 0 -80px 46px -20px rgba(0,0,0,.88) !important; align-items: flex-end !important; padding: 10px !important; }
button.room, button.room * { color: #fff !important; }
button.room:hover { border-color: var(--red) !important; }
#room-all { background: linear-gradient(135deg, #1f1a17, #a6192e) !important; box-shadow: none !important; }
#filters { align-items: end; }

/* ---------- Game ---------- */
.ghead { display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; margin-bottom: 12px; }
.ghead > div:first-child { flex: 1 1 300px; }
.ghead p { margin: 0; line-height: 1.6; }
.gtitle { font-size: clamp(26px, 4vw, 32px); margin: 0 0 4px; }
.gstats { display: flex; gap: 8px; }
.gstats div { background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 8px 14px; text-align: center; }
.gstats b { display: block; font-size: 22px; color: var(--red); white-space: nowrap; }
.gstats span { font-size: 12.5px; color: var(--muted); }
.gmsg { font-size: 16px; line-height: 1.7; margin-top: 4px; }
.gend { text-align: center; padding: 20px 0; }
.gend h2 { font-size: clamp(22px, 3.4vw, 28px); }
#odd-gallery { border: none !important; background: transparent !important; height: auto !important; min-height: 0 !important; }
#odd-gallery .grid-wrap { height: auto !important; max-height: none !important; overflow: visible !important; padding: 0 !important; }
#odd-gallery .grid-container { grid-template-columns: repeat(4, minmax(0, 1fr)) !important; grid-template-rows: none !important; gap: 14px !important; height: auto !important; }
#odd-gallery .icon-button-wrapper, #odd-gallery .icon-buttons { display: none !important; }
#odd-gallery .thumbnail-item { aspect-ratio: 1; width: 100%; height: auto !important; border-radius: 14px !important; background: #fff !important; border: 2px solid var(--line) !important; box-shadow: none !important; transition: transform .2s, border-color .2s; }
#odd-gallery .thumbnail-item:hover { transform: translateY(-4px); border-color: var(--red) !important; }
#reveal:not(:has(.reveal)) { display: none !important; }
.reveal { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; }
.rcard { position: relative; display: block; background: #fff; border: 2px solid var(--line); border-radius: 14px; padding: 10px; text-decoration: none !important; color: var(--ink) !important; animation: flip .5s ease-out; }
.rcard img { width: 100%; height: clamp(120px, 18vw, 190px); object-fit: contain; border-radius: 10px; margin: 0; }
.rcard b { display: block; margin-top: 8px; font-size: 14px; }
.rcard span:not(.rbadge) { font-size: 13px; color: var(--muted); display: block; margin-top: 2px; overflow-wrap: anywhere; }
.rcard.intruder { border-color: #23784a; box-shadow: 0 0 0 3px rgba(35,120,74,.25); }
.rcard.wrong { border-color: var(--red); box-shadow: 0 0 0 3px rgba(166,25,46,.2); }
.rbadge { position: absolute; top: 12px; inset-inline-start: 12px; background: #23784a; color: #fff !important; font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 999px; z-index: 2; }
@keyframes flip { from { transform: rotateY(90deg); } to { transform: none; } }

/* ---------- About ---------- */
.about h2 { font-size: clamp(22px, 3vw, 27px); margin: 30px 0 8px; }
.about p, .about li { font-size: 16px; line-height: 1.7; }
.about ol, .about ul { padding-inline-start: 22px; }
.cards2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
.about h2.first { margin-top: 4px; }
.pair { display: grid; grid-template-columns: minmax(0, 420px) minmax(0, 1fr); gap: 24px; align-items: center; margin: 12px 0 14px; }
.pair .two { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.pair a { text-decoration: none !important; color: var(--ink) !important; font-size: 13.5px; font-weight: 600; text-align: center; }
.pair img { width: 100%; height: 180px; object-fit: contain; background: #f1ebe0; border-radius: 10px; margin: 0 0 6px; }
.pair span { display: block; line-height: 1.4; }
.pair p { margin: 0; font-size: 17px !important; }
.info-card { background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 18px; }
.info-card h3 { font-size: 20px; margin: 4px 0 8px; }
.info-card p, .info-card li { font-size: 15px !important; }
.info-card ul { margin: 0; }
.limits { border-inline-start: 4px solid var(--red); }
.limits li + li { margin-top: 8px; }
.table-scroll { overflow-x: auto; margin-top: 14px; }
.results { width: 100%; border-collapse: collapse; font-size: 15px; margin: 0; font-variant-numeric: tabular-nums; }
.gradio-container .results :is(tr, th, td) { border: none; background: transparent; }
.gradio-container .results th { text-align: start; padding: 10px; border-bottom: 2px solid var(--ink); }
.gradio-container .results td { padding: 10px; border-bottom: 1px solid var(--line); }
.gradio-container .results tr.winner td { background: #fbf1df; font-weight: 600; }
.results td.top { color: var(--red) !important; font-weight: 700; }
.bar { height: 5px; background: var(--line); border-radius: 5px; margin-top: 4px; }
.bar i { display: block; height: 100%; background: var(--red); border-radius: 5px; }
.xgrid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-top: 14px; }
.xcard { background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 10px; }
.xcard img { width: 100%; border-radius: 10px; display: block; margin: 0; }
.xcard h4 { margin: 10px 0 6px; font-size: 16px; }
.xcard > p:not(.xnote) { margin: 0; font-size: 15px; }
.xrow { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 0 8px; font-size: 13.5px; margin: 7px 0; }
.xrow .bar { grid-row: 2; grid-column: 1 / -1; }

/* ---------- Tablet ---------- */
@media (max-width: 900px) {
  .wall { column-count: 3; }
  #rooms { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .cards2 { grid-template-columns: 1fr; }
  .mcard { padding: 10px; }
  .mgrid { gap: 10px; }
  .xgrid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
/* ---------- Phone ---------- */
@media (max-width: 640px) {
  .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .tab-container button { font-size: 13px !important; padding: 11px 5px !important; gap: 2px !important; }
  .pair { grid-template-columns: 1fr; gap: 12px; }
  .mgrid { grid-template-columns: 1fr; gap: 14px; }
  .mcard { padding: 14px; }
  .wall { column-count: 2; column-gap: 10px; }
  .art { margin-bottom: 10px; }
  .overlay { padding: 10px; } .overlay .title { font-size: 14px; }
  .spotlight { grid-template-columns: 1fr; gap: 14px; }
  #rooms { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  button.room { min-height: 110px !important; }
  .reveal, .xgrid { gap: 10px; }
  .reveal { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  #odd-gallery .grid-container { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; gap: 10px !important; }
  .gstats { width: 100%; } .gstats div { flex: 1; padding: 8px 6px; }
  .results { font-size: 13.5px; } .gradio-container .results :is(th, td) { padding: 9px 6px; }
}
@media (prefers-reduced-motion: reduce) { .cam-layer, .cam-ring, .cam-answer, .rcard { animation: none; opacity: 1; } .cam-scan { display: none; } .art img { transition: none; } }
"""

room_css = "".join(f'#room-{i} {{ background-image: url("{room_covers[d]}") !important; background-size: cover !important; }}\n' for i, d in enumerate(class_names))

# Always use the light museum look
force_light = """() => { const u = new URL(window.location); if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u); } }"""


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------
def dept_choices(lang):
    return [(T[lang]["all_depts"], "All")] + [(f"{icons[d]} {dept_name(d, lang)}", d) for d in class_names]


def culture_choices(lang):
    return [(T[lang]["all_cultures"], "All")] + [(c, c) for c in top_cultures]


with gr.Blocks(title="Met Lens", fill_width=True) as demo:
    lang = gr.Radio([EN, AR], value=EN, show_label=False, elem_id="lang")
    hero = gr.HTML(hero_html(EN))
    state = gr.State(None)
    seed = gr.State(42)
    room = gr.State("All")

    with gr.Tab(T[EN]["tab1"]) as tab1:
        with gr.Row(equal_height=False):
            with gr.Column(scale=4):
                image_input = gr.Image(type="pil", label=T[EN]["photo"], sources=["upload", "webcam", "clipboard"], height=340)
                url_input = gr.Textbox(label=T[EN]["link"], placeholder="https://images.metmuseum.org/...jpg")
                identify_button = gr.Button(T[EN]["go"], variant="primary", size="lg")
            with gr.Column(scale=5):
                guide_html = gr.HTML(note(T[EN]["start"], EN))
                with gr.Group(visible=False) as feedback_box:
                    feedback_title = gr.Markdown(f'**{T[EN]["right"]}**')
                    with gr.Row():
                        yes_button = gr.Button(T[EN]["yes"], variant="secondary")
                        no_button = gr.Button(T[EN]["no"], variant="secondary")
                    correct_choice = gr.Dropdown(dept_choices(EN)[1:], label=T[EN]["which"], value=None)
                    feedback_text = gr.Markdown()
        cam_html = gr.HTML()   # the 3 models side by side
        similar_html = gr.HTML()

    with gr.Tab(T[EN]["tab2"]) as tab2:
        with gr.Row():
            query = gr.Textbox(label=T[EN]["query"], placeholder=T[EN]["query_ph"], scale=4)
            search_department = gr.Dropdown(dept_choices(EN), value="All", label=T[EN]["dept"], scale=1)
        search_button = gr.Button(T[EN]["search_go"], variant="primary")
        search_html = gr.HTML(note(T[EN]["search_hint"], EN))

    with gr.Tab(T[EN]["tab3"]) as tab3:
        spotlight = gr.HTML(artwork_of_the_day(EN))
        rooms_title = gr.Markdown(f'### {T[EN]["rooms"]}')
        with gr.Row(elem_id="rooms"):
            room_buttons = [gr.Button(T[EN]["all_room"], elem_id="room-all", elem_classes="room")]
            room_buttons += [gr.Button(f"{icons[d]} {d}", elem_id=f"room-{i}", elem_classes="room") for i, d in enumerate(class_names)]
        with gr.Row(elem_id="filters"):
            culture = gr.Dropdown(culture_choices(EN), value="All", label=T[EN]["culture_f"])
            on_view = gr.Checkbox(label=T[EN]["on_view"], value=False)
            shuffle_button = gr.Button(T[EN]["shuffle"], variant="secondary")
        explore_html = gr.HTML(explore("All", "All", False, 42, EN))

    with gr.Tab(T[EN]["tab5"]) as tab5:
        game = gr.State(None)
        game_html = gr.HTML()
        odd_gallery = gr.Gallery(columns=4, height="auto", object_fit="contain", allow_preview=False,
                                 show_label=False, elem_id="odd-gallery")
        reveal_html = gr.HTML(elem_id="reveal")
        with gr.Row():
            next_button = gr.Button(T[EN]["next_round"], variant="primary", visible=False)
            new_game_button = gr.Button(T[EN]["new_game"], variant="secondary")

    with gr.Tab(T[EN]["tab4"]) as tab4:
        about = gr.HTML(about_html(EN))

    # ---- Events ----
    identify_inputs = [image_input, url_input, lang]
    identify_outputs = [image_input, cam_html, guide_html, similar_html, state, feedback_box, feedback_text]
    # On a phone we scroll to the answer. Each Grad-CAM animation starts when we reach it.
    show_answer = """() => setTimeout(() => {
        const seen = new IntersectionObserver(items => items.forEach(i => { if (i.isIntersecting) { i.target.classList.remove('wait'); seen.unobserve(i.target); } }), {threshold: 0.3});
        document.querySelectorAll('.cam-play.wait').forEach(c => seen.observe(c));
        if (window.innerWidth < 800) document.querySelector('.guide')?.scrollIntoView({behavior: 'smooth'});
    }, 600)"""
    identify_button.click(predict_department, identify_inputs, identify_outputs).success(None, js=show_answer)
    url_input.submit(predict_department, identify_inputs, identify_outputs).success(None, js=show_answer)
    # A new upload clears the old link and starts by itself
    image_input.upload(lambda: "", None, url_input).then(predict_department, identify_inputs, identify_outputs).success(None, js=show_answer)
    yes_button.click(lambda s, c, l: save_feedback(s, True, c, l), [state, correct_choice, lang], feedback_text)
    no_button.click(lambda s, c, l: save_feedback(s, False, c, l), [state, correct_choice, lang], feedback_text)

    search_button.click(search_museum, [query, search_department, lang], search_html)
    query.submit(search_museum, [query, search_department, lang], search_html)

    explore_inputs = [room, culture, on_view, seed, lang]
    for button, value in zip(room_buttons, ["All"] + class_names):
        button.click(lambda v=value: v, None, room).then(explore, explore_inputs, explore_html)
    culture.change(explore, explore_inputs, explore_html)
    on_view.change(explore, explore_inputs, explore_html)
    shuffle_button.click(lambda: random.randint(1, 100_000), None, seed).then(explore, explore_inputs, explore_html)

    odd_gallery.select(choose, [game, lang], [game, game_html, odd_gallery, reveal_html, next_button])
    next_button.click(next_round, [game, lang], [game, game_html, odd_gallery, reveal_html, next_button])
    new_game_button.click(start_game, lang, [game, game_html, odd_gallery, reveal_html, next_button])
    demo.load(start_game, lang, [game, game_html, odd_gallery, reveal_html, next_button])

    # ---- Switch language ----
    def switch_language(l, r, c, v, s, g):
        t = T[l]
        return [hero_html(l),
                gr.update(label=t["tab1"]), gr.update(label=t["tab2"]), gr.update(label=t["tab3"]), gr.update(label=t["tab4"]),
                gr.update(label=t["photo"]), gr.update(label=t["link"]), gr.update(value=t["go"]),
                note(t["start"], l), f'**{t["right"]}**', gr.update(value=t["yes"]), gr.update(value=t["no"]),
                gr.update(label=t["which"], choices=dept_choices(l)[1:]),
                gr.update(label=t["query"], placeholder=t["query_ph"]), gr.update(label=t["dept"], choices=dept_choices(l)),
                gr.update(value=t["search_go"]), note(t["search_hint"], l),
                artwork_of_the_day(l), f'### {t["rooms"]}', gr.update(value=t["all_room"]),
                *[gr.update(value=f"{icons[d]} {dept_name(d, l)}") for d in class_names],
                gr.update(label=t["culture_f"], choices=culture_choices(l)), gr.update(label=t["on_view"]), gr.update(value=t["shuffle"]),
                explore(r, c, v, s, l), about_html(l),
                gr.update(label=t["tab5"]), game_panel(g, l) if g else "", gr.update(value=t["new_game"]),
                gr.update(value=t["next_round"]), ""]

    lang.change(switch_language, [lang, room, culture, on_view, seed, game],
                [hero, tab1, tab2, tab3, tab4, image_input, url_input, identify_button,
                 guide_html, feedback_title, yes_button, no_button, correct_choice,
                 query, search_department, search_button, search_html,
                 spotlight, rooms_title, *room_buttons, culture, on_view, shuffle_button, explore_html, about,
                 tab5, game_html, new_game_button, next_button, cam_html],
                js="(l, ...rest) => { document.querySelector('.gradio-container').dir = (l === 'العربية') ? 'rtl' : 'ltr'; return [l, ...rest]; }")

if __name__ == "__main__":
    demo.launch(css=css + room_css, head=head, js=force_light, theme=gr.themes.Soft(primary_hue="red", neutral_hue="stone"))
