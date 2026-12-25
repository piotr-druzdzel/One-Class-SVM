# One-class SVM: finding outliers without ever seeing one

**A one-class SVM learns the outline of the normal data and flags whatever falls outside. Here it has to find 10 outliers hidden among normal points, trained on normal points only.**

![Left: the learned outline around 4,995 held-out normal points, with 8 of 10 outliers outside it. Right: recall and precision for different values of nu.](images/one-class-svm.png)

## What it shows

- **8 of the 10 outliers lie outside the outline** at nu = 0.01. The other two sit inside the cloud of normal points, where no outline can separate them.
- **Rare events make precision hard.** The same model raises 70 alarms, and 8 of them are real (11 %). With 10 outliers among 5,005 points, even a tiny false alarm rate buries the real ones.
- **`nu` is a budget for alarms, not a quality knob.** From 0.001 to 0.05 the number of alarms grows from 42 to 283 and the number of outliers found stays at 8.
- **A quirk worth knowing:** the outline has two pinholes in the middle of the cloud (the blue specks). With so few support vectors the decision function touches zero there, and 9 ordinary points are flagged.

The code is in [One-Class-SVM.ipynb](One-Class-SVM.ipynb). See also the same data with an [isolation forest](https://github.com/piotr-druzdzel/One-Class-Isolation-Forest).

## Run it

```bash
pip install -r requirements.txt
jupyter lab
```

## Source

The data set and the starting point follow Jason Brownlee's tutorial [One-Class Classification Algorithms for Imbalanced Datasets](https://machinelearningmastery.com/one-class-classification-algorithms/).
