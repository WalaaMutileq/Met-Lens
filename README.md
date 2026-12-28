<img src="results/ga_logo.png" alt="General Assembly logo" width="80">

# Met Lens: Which Museum Department?

![Met Lens](results/cover.png)

Met Lens looks at a photo of an artwork and suggests its department at **The Metropolitan Museum of Art**. It also shows where the model looked.

**[Open the website](https://walaamutileq.github.io/Met-Lens/)** | **[Final notebook](notebooks/Met_Department_Classification.ipynb)** | **[Presentation](presentation/Met_Lens_Presentation.pptx)**

**By:** Walaa Husain | **Capstone project at General Assembly**, DSB PT4 - Bahrain 2026

## The problem
Museum staff look at the real object, not only at a photo. But mistakes can still happen, for two reasons:
- **Objects look the same.** For example, Egyptian and Greek and Roman objects can share the same materials, colors and shapes. And museums keep getting new objects.
- **Not every museum has enough experts.** A 2026 survey in the UK found that [25% of non-national museums lack the right expertise](https://www.museumsassociation.org/museums-journal/news/2026/05/lack-of-staff-is-biggest-challenge-facing-museum-directors-this-year/). So other staff may help to sort the objects.

A mistake can last for a long time. For example, a museum in Springfield (USA) had a war helmet with the [wrong name for more than 100 years](https://www.wamc.org/new-england-news/2013-12-18/rare-artifact-misidentified-found-in-museum-storage).

**My question:** can a model give the staff a second opinion from one photo?

## The solution
A deep learning model that suggests the department from a photo. It is a quick second opinion: the expert checks the real object and makes the final decision.

**Who is it for?** Museum staff and collection managers first, then researchers, students and visitors.

## The data
- **5,000 photos** from [The Met Open Access](https://github.com/metmuseum/openaccess): 1,000 for each department.
- **How I got them:** my Python code asked [The Met Collection API](https://metmuseum.github.io/) for each object, checked that it is free to use, saved its photo and skipped duplicates. See [`download_images.ipynb`](data_preparation/download_images.ipynb).
- **5 departments:** Arms and Armor, Asian Art, Costume Institute, Egyptian Art, Greek and Roman Art.

## The results (800 test photos)
| Model | Test accuracy | F1-score |
|---|---|---|
| **SigLIP 2 + Keras layer (best)** | **0.922** | **0.918** |
| ConvNeXtTiny | 0.884 | 0.878 |
| EfficientNetV2B0 | 0.868 | 0.861 |

- **My goal was 85% accuracy**, and SigLIP 2 reached 92.2%.
- **Easiest department:** Costume Institute. **Hardest:** Egyptian Art (F1 0.85), often mixed with Greek and Roman Art.
- I also tried SVM and Random Forest on the SigLIP 2 features. The results are in the notebook.

![Confusion matrix](results/confusion_matrix_SigLIP2.png)

## The website
Upload a photo, use the camera or paste a museum image link. The website has 5 parts: Identify, Search, Explore, Play and About. It works in English and Arabic.

### How to use it
1. Open **[the website](https://walaamutileq.github.io/Met-Lens/)** on a phone or a computer. No account is needed.
2. Go to **Identify** and upload a photo, take one with the camera, or paste a museum image link.
3. Wait for the models to load. The first visit takes longer.
4. Read the answer: the department and how sure each model is. The color map shows where the model looked.
5. Try the other parts: **Search**, **Explore** and **Play**. You can change the language to Arabic.

![Where each model looked](results/website.png)

- The 3 models run in your browser, so your photo is not sent anywhere.
- The first visit downloads about 150 MB. After that the models are saved in your browser.
- The models were made smaller for the browser, so the percentages can be a little different from the notebook.

## What is in this folder?
| Folder | What is inside |
|---|---|
| [`notebooks/`](notebooks/) | The final notebook, and my earlier attempts in `earlier_attempts/` |
| [`data_preparation/`](data_preparation/) | Code to download, check, clean and explore the photos |
| [`data/`](data/) | A table and a chart about the photos |
| [`results/`](results/) | Charts and results |
| [`presentation/`](presentation/) | My slides |
| [`website/`](website/) | The website code and the smaller models |

**Not here because of the size:** the 5,000 photos (`data_preparation/download_images.ipynb` downloads them) and the full-size models. The website uses smaller copies of them.

## How to run it
- **Website:** open the link above. Or run this in the main folder, then open http://localhost:8000
  ```
  python -m http.server 8000 --directory website
  ```
- **Notebook:** open it in Google Colab with a GPU.

## Limitations
- The model knows only 5 departments. Other artworks still get one of the 5 names.
- It learned from clean museum photos, so phone photos may be harder.

## What comes next
More photos, more departments, phone photos, and more Egyptian, Greek and Roman examples.

## Credits
- Photos and data: [The Met Open Access](https://www.metmuseum.org/about-the-met/policies-and-documents/open-access) (public domain)
- [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) by Google (Apache 2.0). ConvNeXtTiny and EfficientNetV2B0 from Keras.
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) by Microsoft (MIT)

This is a student project. It is not an official website of The Met or General Assembly.
