package ml.metrics;

public class Metrics {

    // R² Score (Régression)
    public static double r2Score(double[] yTrue, double[] yPred) {

        int n = yTrue.length;

        double meanY = 0.0;
        for (int i = 0; i < n; i++) {
            meanY += yTrue[i];
        }
        meanY /= n;

        double sTot = 0.0;
        double sRes = 0.0;

        for (int i = 0; i < n; i++) {
            sTot += Math.pow(yTrue[i] - meanY, 2);
            sRes += Math.pow(yTrue[i] - yPred[i], 2);
        }

        if (sTot == 0) {
            return 0.0;
        }

        return 1 - (sRes / sTot);
    }


    // Accuracy (Classification)
    public static double accuracy(double[] yTrue, double[] yPred) {

        int n = yTrue.length;
        int correct = 0;

        for (int i = 0; i < n; i++) {
            if (yTrue[i] == Math.round(yPred[i])) {
                correct++;
            }

        }

        return (double) correct / n;
    }


    // Mean Squared Error (Régression)
    public static double mse(double[] yTrue, double[] yPred) {

        int n = yTrue.length;
        double sum = 0.0;

        for (int i = 0; i < n; i++) {
            double diff = yTrue[i] - yPred[i];
            sum += diff * diff;
        }

        return sum / n;
    }

}