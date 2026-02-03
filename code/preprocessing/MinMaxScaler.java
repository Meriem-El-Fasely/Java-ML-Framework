package ml.preprocessing;

public class MinMaxScaler implements Preprocessor {

    // Attributs
    private double[] min;
    private double[] max;
    private boolean fitted = false;

    // Fit : calcule min et max sur le train set
    @Override
    public void fit(double[][] dataset) {
        int nc = dataset[0].length - 1; // nc nombre de colonnes

        min = new double[nc];
        max = new double[nc];

        // Initialisation
        for (int j = 0; j < nc; j++) {
            min[j] = dataset[0][j];
            max[j] = dataset[0][j];
        }

        // Recherche min / max
        for (int i = 0; i < dataset.length; i++) {
            for (int j = 0; j < nc; j++) {
                if (dataset[i][j] < min[j]) {
                    min[j] = dataset[i][j];
                }
                if (dataset[i][j] > max[j]) {
                    max[j] = dataset[i][j];
                }
            }
        }

        fitted = true;
    }

    // Transform : applique la normalisation
    @Override
    public double[][] transform(double[][] dataset) {
        if (!fitted) {
            throw new IllegalStateException("Le scaler n'est pas encore entraîné");
        }

        int nl = dataset.length; // nombre de lignes (observations)
        int nc = dataset[0].length; // nombre de colonnes (features + label)

        //On crée un nouveau dataset 👉 Même taille que l’original 👉 On ne modifie jamais le dataset d’origine : scaled
        double[][] scaled = new double[nl][nc];

        for (int i = 0; i < nl; i++) {
            for (int j = 0; j < nc - 1; j++) { // features seulement
                //On normalise uniquement les features
                if (max[j] == min[j]) {
                    scaled[i][j] = 0.0;
                } else {
                    scaled[i][j] = (dataset[i][j] - min[j]) / (max[j] - min[j]);
                }
            }
            // recopier la cible sans modification
            scaled[i][nc - 1] = dataset[i][nc - 1]; //(Le label ne doit JAMAIS être normalisé)
        }

        return scaled;
    }

    // Fit + Transform
    @Override
    public double[][] fitTransform(double[][] dataset) {
        fit(dataset);
        return transform(dataset);
    }
}
