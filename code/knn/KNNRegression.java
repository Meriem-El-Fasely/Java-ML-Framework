package ml.knn;

import ml.core.MLModel;
import ml.metrics.Metrics;
import java.util.Arrays;

public class KNNRegression extends MLModel {

    // Attributs
    private int k;
    private double[][] trainingData;

    // Constructeur
    public KNNRegression(int k) {
        super("KNN Regression (k= " + k + ")");
        if (k <= 0) {
            throw new IllegalArgumentException("k doit être > 0");
        }
        this.k = k;
    }

    // Entraînement : mémorisation des données
    @Override
    public void train(double[][] dataset) {
        this.trainingData = dataset;
    }

    // Prédiction
    @Override
    public double predict(double[] input) { // input point a predire
        int n = trainingData.length;

        double[] distances = new double[n];
        double[] labels = new double[n];

        // Calcul des distances
        for (int i = 0; i < n; i++) {
            // Extraction des features
            double[] features = new double[input.length];
            for (int j = 0; j < input.length; j++) {
                features[j] = trainingData[i][j]; // copie x1..input.length pas plus
            }
            distances[i] = euclideanDistance(features, input);  //distance entre input et le point i
            labels[i] = trainingData[i][input.length]; // la valeur cible y du point i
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

        // Moyenne des k plus proches voisins
        double sum = 0.0;
        for (int i = 0; i < k; i++) {
            sum += labels[i];
        }

        return sum / k;
    }

    // Score R2
    @Override
    public double score(double[][] testSet) {
        int n = testSet.length;

        double[] yTrue = new double[n];
        double[] yPred = new double[n];

        for (int i = 0; i < n; i++) {
            yTrue[i] = testSet[i][testSet[i].length - 1];
           // prend juste les features du point de test, ignore le label ex(testset[i],3) atakhod 3 mn testset
            yPred[i] = predict(Arrays.copyOf(testSet[i], testSet[i].length - 1));
        }

        return Metrics.r2Score(yTrue, yPred);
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
