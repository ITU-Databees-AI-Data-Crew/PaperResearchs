from sklearn.preprocessing import StandardScaler


def preprocess_dataset(dataset):
    X_train, X_test, y_train, y_test = dataset

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


def preprocess_datasets(datasets):
    return {
        name: preprocess_dataset(dataset)
        for name, dataset in datasets.items()
    }