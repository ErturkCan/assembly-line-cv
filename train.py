import argparse

from ultralytics import YOLO


def train(data_yaml, model_name, epochs, img_size, batch_size, output_dir, device=None, plots=True):
    model = YOLO(model_name)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        project=output_dir,
        name="defect_detector",
        # Save best weights based on validation mAP
        save=True,
        val=True,
        plots=plots,
        device=device,
    )

    print("\nTraining complete.")
    print(f"Best weights saved to: {model.trainer.best}")
    score = results.results_dict.get('metrics/mAP50(B)')
    print(f"mAP@0.5: {score:.4f}" if score is not None else 'mAP@0.5: unavailable')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8 defect detection model")
    parser.add_argument("--data", default="data/defects.yaml", help="Dataset config YAML")
    parser.add_argument("--model", default="yolov8n.pt", help="Weights, or yolov8n.yaml for random init")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--output", default="runs/train")
    parser.add_argument("--device", default=None, help="cpu, mps or a CUDA index; Ultralytics picks one if unset")
    parser.add_argument("--no-plots", action="store_true", help="Skip training plots (they may fetch a font)")
    args = parser.parse_args()

    train(args.data, args.model, args.epochs, args.imgsz, args.batch, args.output, args.device, not args.no_plots)
