package ml.linear;

import ml.core.MLModel;
import ml.metrics.Metrics;

public class LinearRegression extends MLModel {

    //Attributs
    private double slope;        // m
    private double intercept;    // b
    private double learningRate; // α
    private int numEpochs;       // nombre d'itérations


    //Constructeurs
    public LinearRegression(){
        super("Linear Regression");
        this.slope = 0.0;
        this.intercept = 0.0;
        this.learningRate = 0.01;
        this.numEpochs = 1000;
    }
    public LinearRegression(double learningRate, int numEpochs){
        super("Linear Regression");
        this.learningRate = learningRate;
        this.numEpochs = numEpochs;
        this.slope = 0.0;
        this.intercept = 0.0;
    }


    //Implémentation des Méthodes publiques
    @Override
    public void train(double[][] dataset){
        if(!isDatasetValid(dataset)){
            throw new IllegalArgumentException("Dataset invalide"); //arrête le programme;argument incorrect
        }
        initializeParameters();
        gradientDescentLoop(dataset);
    }


    @Override
    public double predict(double[] input){
        double x = input[0];
        return slope * x + intercept;
    }


    @Override
    public double score(double[][] testSet){
        int n = testSet.length;

        double[] yTrue = new double[n];
        double[] yPred = new double[n];

        for(int i = 0; i < n; i++){
            yTrue[i] = testSet[i][1];
            yPred[i] = predict(new double[]{testSet[i][0]});
            //prends la feature x = testSet[i][0] la mets dans un tableau double[] appelles predict(double[] input)
        }

        return Metrics.r2Score(yTrue, yPred);
    }


    //Méthodes privées
    private void initializeParameters(){
        this.slope = 0.0;
        this.intercept = 0.0;
    }

    private boolean isDatasetValid(double[][] dataset){
        if (dataset == null || dataset.length == 0) {
            return false;
        }

        // Vérifie que chaque ligne contient 2 colonnes (x, y)
        for (int i = 0; i < dataset.length; i++) {
            if (dataset[i].length != 2) {
                return false;
            }
        }
        return true;
    }


    private void gradientDescentLoop(double[][] dataset){
        for(int epoch = 0; epoch < numEpochs; epoch++){
            double[] grads = computeGradients(dataset);
            updateParameters(grads[0], grads[1]);

            //affiche le coût toutes les 100 itérations
            if (epoch % 100 == 0) {
                double cost = computeCost(dataset);
                System.out.println("Epoch " + epoch + " | Cost = " + cost);
            }
        }
    }

    private double[] computeGradients(double[][] dataset) {
        int n = dataset.length;

        double gradSlope = 0.0;
        double gradIntercept = 0.0;

        // Pour chaque exemple du dataset
        for (int i = 0; i < n; i++) {
            double x = dataset[i][0];           // feature
            double y = dataset[i][1];           // target

            double yPred = slope * x + intercept;   // prédiction actuelle
            double error = yPred - y;               // (ŷ - y)

            gradSlope += error * x;
            gradIntercept += error;
        }

        // Normalisation 2/n
        gradSlope = (2.0 / n) * gradSlope;
        gradIntercept = (2.0 / n) * gradIntercept;

        return new double[]{gradSlope, gradIntercept};
    }

    private void updateParameters(double gradSlope, double gradIntercept){
        this.slope -= learningRate * gradSlope;
        this.intercept -= learningRate * gradIntercept;
    }


    private double computeCost(double[][] dataset){
        int n = dataset.length;
        double sum = 0.0;

        for(int i = 0; i < n; i++){
            double x = dataset[i][0];
            double y = dataset[i][1];
            double yPred = slope * x + intercept;
            double error = yPred - y;
            sum += error * error;
        }
        return sum / n;
    }








}
