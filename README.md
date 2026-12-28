# Met Lens

Give Met Lens a photo of an artwork, and it suggests its department at The Metropolitan Museum of Art. It also shows where the model looked (Grad-CAM).

**Website:** https://walaamutileq.github.io/Met-Lens/

## The 5 departments
Arms and Armor, Asian Art, Costume Institute, Egyptian Art, Greek and Roman Art

## The models (800 test photos)
| Model | Test accuracy | F1 |
|---|---|---|
| **SigLIP 2 + Keras layer** | **0.922** | **0.918** |
| ConvNeXtTiny | 0.884 | 0.878 |
| EfficientNetV2B0 | 0.868 | 0.861 |

## How the website works
- The 3 models run in your browser. Your photo is not sent anywhere.
- The first visit downloads the models (about 150 MB). After that they are saved in your browser.
- The models were made smaller for the browser, so the percentages can be a little different from the notebook.

## Limitations
- The models know only 5 departments.
- They learned from clean museum photos, so phone photos may be harder.

## Credits
- Photos and data: [The Met Open Access](https://www.metmuseum.org/about-the-met/policies-and-documents/open-access) (public domain)
- [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) by Google (Apache 2.0), ConvNeXtTiny and EfficientNetV2B0 from Keras
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) by Microsoft (MIT)

This is a student project. It is not an official website of The Met.
