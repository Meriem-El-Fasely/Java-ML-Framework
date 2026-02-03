package ml.knn;

import ml.core.MLModel;
import ml.metrics.Metrics;
import java.util.Arrays;

public class KNNClassification extends MLModel {

    // Attributs
    private int k;
    private double[][] trainingData;

    // Constructeur
    public KNNClassification(int k) {
        super("KNN Classification (k=" + k + ")");
        if (k <= 0) {
            throw new IllegalArgumentException("k doit être > 0");
        }
        this.k = k;
    }

    // Méthodes publiques
    @Override
    public void train(double[][] dataset) {
        this.trainingData = dataset;
    }

         // Prédiction
    @Override
    public double predict(double[] input) {
        int n = trainingData.length;

        double[] distances = new double[n];
        double[] labels = new double[n];

        // Distances
        for (int i = 0; i < n; i++) {
            double[] features = new double[input.length];
            for (int j = 0; j < input.length; j++) {
                features[j] = trainingData[i][j];
            }
            distances[i] = euclideanDistance(features, input);
            labels[i] = trainingData[i][input.length];
        }

        // Tri par distance
        for (int i = 0; i < n - 1; i++) {
            for (int j = i + 1; j < n; j++) {
                if (distances[j] < distances[i]) {
                    double tmpD = distances[i];
                    distances[i] = distances[j];
                    distances[j] = tmpD;

                    double tmpL = labels[i];
                    labels[i] = labels[j];
                    labels[j] = tmpL;
                }
            }
        }

        // Vote majoritaire
        int count0 = 0;
        int count1 = 0;

        for (int i = 0; i < k; i++) {
            if (Math.round(labels[i]) == 0) count0++;// Math.round assure que le label est bien 0 ou 1
            else count1++;
        }

        return (count1 > count0) ? 1.0 : 0.0;
    }

    // Accuracy
    @Override
    public double score(double[][] testSet) {
        int n = testSet.length;

        double[] yTrue = new double[n];
        double[] yPred = new double[n];

        for (int i = 0; i < n; i++) {
            yTrue[i] = testSet[i][testSet[i].length - 1]; // on fait length - 1 parce que l'indice commence a 0 c'est pourqui on annule 1
            yPred[i] = predict(Arrays.copyOf(testSet[i], testSet[i].length - 1));
        }

        return Metrics.accuracy(yTrue, yPred);
    }

    // Distance euclidienne
    private double euclideanDistance(double[] a, double[] b) {
        double sum = 0.0;
        for (int j = 0; j < a.length; j++) {
            double diff = a[j] - b[j];
            sum += diff * diff;
        }
        return Math.sqrt(sum);
    }
}
