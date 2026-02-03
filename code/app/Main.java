package ml.app;

import ml.linear.LinearRegression;
import ml.knn.KNNRegression;
import ml.knn.KNNClassification;
import ml.preprocessing.MinMaxScaler;
import ml.preprocessing.StandardScaler;
import ml.model_selection.DataUtils;
import ml.model_selection.DataUtils.SplitResult;

public class Main {

    public static void main(String[] args) {


        // RÉGRESSION
        double[][] regressionData = {
                {1,  3.1},
                {2,  4.9},
                {3,  7.2},
                {4,  9.0},
                {5, 11.3},
                {6, 13.1},
                {7, 15.2},
                {8, 16.8},
                {9, 19.4},
                {10, 21.0},
                {11, 22.7},
                {12, 24.9},
                {13, 27.1},
                {14, 28.8},
                {15, 31.0},
                {16, 33.4},
                {17, 35.2},
                {18, 36.7},
                {19, 39.1},
                {20, 41.0}
        };



        SplitResult regSplit = DataUtils.trainTestSplit(regressionData, 0.2, 42);

        // SANS PRÉTRAITEMENT
        LinearRegression lr1 = new LinearRegression(0.01, 1000);
        lr1.printStatus();
        lr1.train(regSplit.trainSet);
        System.out.println("R2 Linear Regression (sans scaler) = " + lr1.score(regSplit.testSet));

        //AVEC MINMAX SCALER
        MinMaxScaler minMax = new MinMaxScaler();
        double[][] regTrainMM = minMax.fitTransform(regSplit.trainSet);
        double[][] regTestMM = minMax.transform(regSplit.testSet);

        LinearRegression lr2 = new LinearRegression(0.01, 1000);
        lr2.printStatus();
        lr2.train(regTrainMM);
        System.out.println("R2 Linear Regression (MinMax) = " + lr2.score(regTestMM));

        //AVEC STANDARD SCALER
        StandardScaler standard = new StandardScaler();
        double[][] regTrainStd = standard.fitTransform(regSplit.trainSet);
        double[][] regTestStd = standard.transform(regSplit.testSet);

        LinearRegression lr3 = new LinearRegression(0.001, 2000);
        lr3.printStatus();
        lr3.train(regTrainStd);
        System.out.println("R2 Linear Regression (StandardScaler) = " + lr3.score(regTestStd));

        //KNN RÉGRESSION : plusieurs k
        int[] ks = {1, 3, 5};

        for (int k : ks) {
            KNNRegression knnReg = new KNNRegression(k);
            knnReg.printStatus();
            knnReg.train(regTrainMM);
            System.out.println("R2 KNN Regression (k=" + k + ") = " + knnReg.score(regTestMM));
        }

        // CLASSIFICATION
        double[][] classificationData = {
                {1.0, 1.0, 0},
                {1.2, 0.9, 0},
                {0.9, 1.1, 0},
                {1.1, 1.2, 0},
                {0.8, 1.0, 0},
                {1.0, 1.3, 0},
                {1.3, 1.1, 0},
                {0.9, 0.8, 0},

                {3.0, 3.0, 1},
                {3.2, 2.9, 1},
                {2.9, 3.1, 1},
                {3.1, 3.2, 1},
                {2.8, 3.0, 1},
                {3.0, 3.3, 1},
                {3.3, 3.1, 1},
                {2.9, 2.8, 1}
        };



        SplitResult clfSplit = DataUtils.trainTestSplit(classificationData, 0.3, 2);

        MinMaxScaler scalerClf = new MinMaxScaler();
        double[][] clfTrain = scalerClf.fitTransform(clfSplit.trainSet);
        double[][] clfTest = scalerClf.transform(clfSplit.testSet);

        for (int k : ks) {
            KNNClassification knnClf = new KNNClassification(k);
            knnClf.printStatus();
            knnClf.train(clfTrain);
            System.out.println("Accuracy KNN Classification (k=" + k + ") = " + knnClf.score(clfTest));
        }
    }
}
