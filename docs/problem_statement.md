# Problem statement (draft: edit before submitting)

1. STL-10 has only 500 labelled images per class (5,000 in total) but 100,000 unlabelled images, so a 10-class object recogniser must be trained from very little labelled data.
2. We learn a visual vocabulary by clustering dense SIFT descriptors of the *unlabelled* images with k-means, describe every image as a bag-of-visual-words histogram, and classify it with an SVM.
3. We report test accuracy and the confusion matrix, comparing vocabularies built from unlabelled vs labelled images and vocabulary sizes from 50 to 2,000 words, against a raw-pixel baseline.

---

Notes for the write-up (Step 6):

- Lectures used: L5 (SIFT descriptor), L12 (k-means, bag of visual words), L11 (SVM, soft margin C).
- "Unlabelled" images still come from similar categories (plus other animals and vehicles), so
  they cover the appearance of local patches well without needing any annotation.
- Evaluation: `full` protocol = train 5,000 / test 8,000; `folds` = official 10 x 1,000 training folds,
  mean +/- std. The test set is never used for building the vocabulary or choosing C.
