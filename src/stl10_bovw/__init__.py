"""stl10_bovw: classical object recognition on STL-10 with a visual vocabulary.

Pipeline (COM404 lectures in brackets):

    dense SIFT descriptors (L5)
        -> k-means visual vocabulary built from unlabelled images (L12)
        -> bag-of-visual-words histograms (L12)
        -> SVM classifier with C tuned by cross-validation (L11)
        -> accuracy, per-class accuracy, macro-F1, confusion matrix
        -> McNemar's test: labelled vs unlabelled vocabulary, image by image

No deep learning is used anywhere in this package.
"""

__version__ = "0.1.0"
