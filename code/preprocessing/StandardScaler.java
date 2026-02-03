package ml.preprocessing;

public class StandardScaler implements Preprocessor {

    // Attributs
    private double[] mean;
    private double[] std;
    private boolean fitted = false;

    // Calcule moyenne et écart-type (sur le train set)
    @Override
    public void fit(double[][] dataset) {
        int nl = dataset.length; // nombre de ligne
        int nc = dataset[0].length - 1; // nombre de colonnes exclut le label

        mean = new double[nc];
        std = new double[nc];

        //Calcul des moyennes
        for (int j = 0; j < nc; j++) {
            double sum = 0.0;
            for (int i = 0; i < nl; i++) {
                sum += dataset[i][j];
            }
            mean[j] = sum / nl;
        }

        //  Calcul des écarts-types
        for (int j = 0; j < nc; j++) {
            double sum = 0.0;
            for (int i = 0; i < nl; i++) {
                double diff = dataset[i][j] - mean[j];
                sum += diff * diff;
            }
            std[j] = Math.sqrt(sum / nl);
        }

        fitted = true;
    }

    // Applique la standardisation
    @Override
    public double[][] transform(double[][] dataset) {
        if (!fitted) {
            throw new IllegalStateException("Le scaler n'est pas encore entraîné");
        }

        int nl = dataset.length;
        int nc = dataset[0].length;

        double[][] scaled = new double[nl][nc];

        for (int i = 0; i < nl; i++) {
            for (int j = 0; j < nc - 1; j++) { // features seulement
                if (std[j] == 0) {
                    scaled[i][j] = 0.0;
                } else {
                    scaled[i][j] = (dataset[i][j] - mean[j]) / std[j];
                }
            }
            // recopier la cible sans modification
            scaled[i][nc - 1] = dataset[i][nc - 1];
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
