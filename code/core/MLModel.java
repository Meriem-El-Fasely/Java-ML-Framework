package ml.core;

public abstract class MLModel {
    // Attributs
    protected String name;

    //Constructeur
    public MLModel(String name){
        this.name = name;
    }

    //Méthodes publiques
    public void printStatus(){
        System.out.println (" Modèle : " + name + " prêt.");
    }
    public abstract void train(double[][] dataset);

    public abstract double predict(double[] input);

    public double[] predict(double[][] inputs){
        double[] preds = new double[inputs.length];
        for(int i = 0; i < inputs.length; i++){
            preds[i] = predict(inputs[i]);
        }
        return preds;
    }

    public abstract double score(double[][] testSet);

    //getter
    public String getName(){
        return this.name;
    }


}
