import numpy as np
import matplotlib.pyplot as plt

from config import (
    FASHION_LABELS,
    IMAGE_SIZE,
    N_CLASSES,
    FIGURES_DIR
)


def visualize_samples(datasets, save=False, show=True):
    fig, axes = plt.subplots(
        len(datasets),
        N_CLASSES,
        figsize=(16, 4),
        squeeze=False
    )

    for row, (name, dataset) in enumerate(datasets.items()):
        X_train, X_test, y_train, y_test = dataset

        for label in range(N_CLASSES):
            idx = np.where(y_train == label)[0][0]

            ax = axes[row, label]

            ax.imshow(
                X_train[idx].reshape(IMAGE_SIZE, IMAGE_SIZE),
                cmap="gray"
            )

            title = (
                str(label)
                if name == "MNIST"
                else FASHION_LABELS[label]
            )

            ax.set_title(title, fontsize=9)
            ax.axis("off")

    fig.suptitle("MNIST vs Fashion-MNIST")
    fig.tight_layout()

    if save:
        FIGURES_DIR.mkdir(exist_ok=True)

        fig.savefig(
            FIGURES_DIR / "dataset_samples.png",
            dpi=300,
            bbox_inches="tight"
        )

    if show:
        plt.show()
    else:
        plt.close(fig)