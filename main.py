from src.model import load_data, train_model

def main():
    data_path = 'data/train.csv'
    X, y = load_data(data_path)
    model, mse, r2 = train_model(X, y)
    print(f"Model trained successfully!")
    print(f"Mean Squared Error: {mse:.2f}")
    print(f"R² Score: {r2:.4f}")
    predicted_price = model.predict(new_house)
    print(f"Predicted Price for new house: ${predicted_price[0]:,.2f}")
    new_house = [[2500, 4, 3]]  # square footage, bedrooms, bathrooms

if __name__ == "__main__":
    main()