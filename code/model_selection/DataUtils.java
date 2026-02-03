package ml.model_selection;

import java.util.Random;

public class DataUtils {

    // Classe interne pour contenir le résultat du split
    public static class SplitResult {
        public double[][] trainSet;
        public double[][] testSet;
    }

    // Méthode trainTestSplit
    public static SplitResult trainTestSplit(double[][] dataset, double testRatio, long seed) {

        if (dataset == null || dataset.length == 0) {
            throw new IllegalArgumentException("Dataset invalide");
        }

        int n = dataset.length;

        // Création des indices
        int[] indices = new int[n];
        for (int i = 0; i < n; i++) {
            indices[i] = i;
        }

        // Mélange des indices (Fisher–Yates)
        Random rand = new Random(seed);
        for (int i = n - 1; i > 0; i--) {
            int j = rand.nextInt(i + 1);
            int tmp = indices[i];
            indices[i] = indices[j];
            indices[j] = tmp;
        }

        // Tailles train / test
        int testSize = (int) (testRatio * n);
        int trainSize = n - testSize;

        double[][] trainSet = new double[trainSize][];
        double[][] testSet = new double[testSize][];

        // Remplissage des tableaux
        for (int i = 0; i < trainSize; i++) {
            trainSet[i] = dataset[indices[i]];
        }

        for (int i = 0; i < testSize; i++) {
            testSet[i] = dataset[indices[trainSize + i]];
        }

        //  Résultat
        SplitResult result = new SplitResult();
        result.trainSet = trainSet;
        result.testSet = testSet;

        return result;
    }
}
